"""Checks for image-only training and inference."""
import unittest

import numpy as np
import torch

from src.criterion.benchmark import (
    position_loss, grayscale_band, latent_checks, ocular_loss, paired_summary, motion_scores, compare_motion,
    representation_loss, separation_ratios, siamese_loss, diversity_loss, group_profile,
)
from src.preprocessing.clean_process import (
    OUT, batch, corrupt, aligned, CASES, paired_views, local_shift, eye_mask, camera_pair, siamese_views,
)
from src.upscale.encode_decode import PositionFrames, PositionRestorer, EyeRepresentation, EyeEncoder, eye_input


class RepresentationTests(unittest.TestCase):
    def test_siamese_symmetry_and_gradients(self):
        z = torch.randn(5,8,16,7,12,requires_grad=True)
        loss = siamese_loss(z)
        pairs = [(z[i]-z[j]).square().mean() for i in range(5) for j in range(i)]
        torch.testing.assert_close(loss,torch.stack(pairs).mean()+diversity_loss(z.mean(0)))
        torch.testing.assert_close(loss,siamese_loss(z.flip(0)))
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue((z.grad.abs().flatten(1).sum(1)>0).all())
        self.assertGreater(siamese_loss(torch.zeros_like(z)).item(),0)
        with self.assertRaises(ValueError):
            siamese_loss(z[:1])

    def test_siamese_inputs_keep_source_order(self):
        x = torch.rand(16,3,64,64)
        def sample():
            return torch.stack(list(siamese_views(x,torch.Generator().manual_seed(529))))
        views = sample()
        torch.testing.assert_close(views,sample())
        self.assertEqual(views.shape,(5,*x.shape))
        torch.testing.assert_close(views[0],x)
        for i in range(5):
            for j in range(i):
                self.assertTrue((views[i]!=views[j]).flatten(1).any(1).all())

    def test_clip_percentiles_use_clip_means(self):
        profile = group_profile([0,0,1,1,1,1],["a","a","b","c","c","c"])
        self.assertAlmostEqual(profile["mean"],2/3)
        self.assertAlmostEqual(profile["p10"],.2)

    def test_ratio_ignores_global_scale(self):
        common = dict(groups=np.array(["a","a","b"]),cases=np.zeros((3,2)))
        previous,pure = common.copy(),common.copy()
        for name,scale,store in (("reconstruction",1,previous),("latent",2,previous),("pure",4,pure)):
            store[name+"_pair"] = np.array([1,1,2])*scale
            store[name+"_different"] = np.array([2,2,4])*scale
        result = separation_ratios(previous,pure)
        self.assertEqual(result["pure"],.5)
        self.assertEqual(result["pure_minus_latent"]["ci"],[0,0])
        multi = dict(common,siamese_pair=np.array([1,1,2]),siamese_different=np.array([4,4,8]))
        result = separation_ratios(previous,pure,multi)
        self.assertEqual(result["siamese_minus_pure"]["ci"],[-.25,-.25])
        with self.assertRaises(ValueError):
            separation_ratios(previous,pure,dict(multi,cases=np.ones((3,2))))
        pure["pure_different"] *= 0
        with self.assertRaises(ValueError):
            separation_ratios(previous,pure)

    def test_pure_loss_penalizes_constant_and_duplicate_features(self):
        independent = torch.tensor([[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.]])[:,:,None,None]
        duplicate = independent[:,0:1].expand_as(independent)
        def loss(x):
            return representation_loss(x,x,torch.zeros_like(x))
        self.assertEqual(loss(independent).item(),0)
        self.assertGreater(loss(duplicate).item(),0)
        self.assertGreater(loss(torch.ones_like(independent)).item(),0)

    def test_encoder_only_gradient_and_matching_initialization(self):
        torch.manual_seed(935)
        encoder = EyeEncoder()
        torch.manual_seed(935)
        torch.testing.assert_close(encoder.state_dict(),EyeRepresentation().encoder.state_dict())
        student = encoder(torch.rand(8,1,28,48))
        self.assertEqual(student.shape,(8,16,7,12))
        teacher = torch.randn_like(student,requires_grad=True)
        representation_loss(student,teacher,torch.ones(8,1,7,12)).backward()
        self.assertIsNone(teacher.grad)
        for p in encoder.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(),0)

    def test_stationary_only_scores_half(self):
        groups = np.array(["first","second"])
        stationary = np.zeros((1,2))
        pixels = dict(groups=groups,trial_hit=stationary,trial_false_alarm=stationary)
        models = dict(groups=groups,trial_hit=np.array([[0,0],[1,1]]),trial_false_alarm=np.zeros((2,2)))
        cell = compare_motion(models,pixels)["trial"]
        self.assertEqual(cell["pixels"],.5)
        self.assertEqual(cell["latent"],1.)
        self.assertEqual(cell["gain_over_reconstruction"]["ci"],[.5,.5])
        cell = compare_motion(models,pixels,pixels)["trial"]
        self.assertEqual(cell["pure_minus_hybrid"]["change"],-.5)
        cell = compare_motion(models,pixels,pixels,pixels)["trial"]
        self.assertEqual(cell["profiles"]["siamese"]["p10"],.5)
        self.assertEqual(cell["siamese_minus_hybrid"]["change"],-.5)
        with self.assertRaises(ValueError):
            compare_motion(models,dict(pixels,groups=groups[::-1]))

    def test_displacement_is_local_and_subpixel(self):
        image = torch.arange(64).float().expand(2,1,64,64)
        for count,a,b in ((68,36,42),(106,66,75)):
            xy = torch.zeros(2,count,2)
            xy[:,a:b] = torch.tensor([22,20])
            xy[:,b:b+b-a] = torch.tensor([42,20])
            mask = eye_mask(xy)
            shifted = local_shift(image,mask,torch.tensor([.5,-4.]))
            self.assertTrue(torch.equal(shifted[mask==0],image[mask==0]))
            for center in (22,42):
                torch.testing.assert_close(shifted[:,0,20,center],torch.tensor([center-.5,center+4.]))
            self.assertTrue(torch.equal(shifted[:,:,32:],image[:,:,32:]))

    def test_no_motion_and_direction_controls(self):
        x = torch.zeros(3,4)
        y = torch.ones_like(x)
        scores = motion_scores(x,y,-y,x,torch.stack([x[0],y[0],-y[0]]),
                               torch.stack([y[0],-y[0],x[0]]))
        self.assertEqual(scores["hit"].tolist(),[1,0,0])
        self.assertEqual(scores["false_alarm"].tolist(),[0,1,1])
        self.assertEqual(scores["cosine"].tolist(),[1,-1,0])
        self.assertFalse(motion_scores(x,x,x,x,x,x)["direction"].any())

    def test_stationary_noise_is_independent_and_reproducible(self):
        gray = torch.full((2,1,64,64),.5)
        def draw():
            return camera_pair(gray,gray,1,torch.Generator().manual_seed(507))
        a,b,c = draw()
        self.assertFalse(torch.equal(a,b))
        self.assertFalse(torch.equal(a,c))
        torch.testing.assert_close((a,b,c),draw())

    def test_different_conditions_reproducible(self):
        x = torch.rand(14,3,64,64)
        views = list(paired_views(x,1870))
        self.assertTrue((views[0][1]!=views[1][1]).all())
        torch.testing.assert_close(views,list(paired_views(x,1870)))

    def test_equal_weight_per_clip(self):
        report = paired_summary(np.zeros(4),np.array([1,0,0,0]),["a","b","b","b"])
        self.assertEqual(report["change"],.5)

    def test_ties_fail_and_displacement_has_direction(self):
        sign = torch.ones(16,dtype=torch.long)
        for z,expected in [(torch.zeros(16,16,7,12),0), (torch.randn(16,16,7,12),1)]:
            result = latent_checks(z,z,z,z.roll(1,3),sign)
            for key in ("retrieval","shift"):
                self.assertTrue((result[key]==expected).all())
            self.assertFalse(latent_checks(z,z,z,z.roll(1,3),-sign)["shift"].any())

    def test_masked_student_and_frozen_teacher(self):
        z,y = EyeRepresentation()(eye_input(torch.rand(2,3,64,64)))
        self.assertEqual(z.shape,(2,16,7,12))
        self.assertEqual(y.shape,(2,1,56,96))
        teacher = (z.detach()+1).requires_grad_()
        mask = torch.ones(2,1,7,12)
        loss = ocular_loss(y,y.detach(),z,teacher,mask)
        self.assertAlmostEqual(loss.item(),.30,places=5)
        z.retain_grad()
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(z.grad.abs().sum().item(),0)


class PositionTests(unittest.TestCase):
    def test_position_loss_preserves_edge_location(self):
        ref = torch.zeros(1,3,64,64)
        ref[:,:,18:23,20:40] = .75
        output = torch.nn.functional.interpolate(ref,scale_factor=2,mode="nearest")
        detail = grayscale_band(output)
        self.assertEqual(position_loss(output,ref,detail).item(),0)
        shifted = output.roll(4,dims=3)
        self.assertGreater(position_loss(shifted,ref,detail).item(),0)
        torch.testing.assert_close(PositionRestorer()(ref,output),output)

    @unittest.skipUnless((OUT/"lapa_position.pt").exists(),"requires position weights")
    def test_position_crop_shift(self):
        # Away from padding a two-pixel source shift must produce four output pixels.
        model = PositionFrames("lapa")
        x = torch.rand(1,3,64,64)
        original,shifted = model(torch.cat([x,x.roll(2,dims=3)]))
        torch.testing.assert_close(original[:,12:-12,12:-16],shifted[:,12:-12,16:-12],
                                   rtol=0,atol=1/255+1e-6)


    def test_perturbations(self):
        x = torch.full((8,3,64,64),.5)
        for case in CASES:
            a,b = [corrupt(x,case,torch.Generator().manual_seed(19)) for _ in range(2)]
            torch.testing.assert_close(a,b)
            self.assertEqual(x.shape,a.shape)
            self.assertTrue(((a>=0)&(a<=1)).all())
        self.assertEqual(batch(x,torch.Generator().manual_seed(33)).shape,x.shape)

    def test_alignment(self):
        low,detail,_ = aligned(np.full((144,144,3),128,np.uint8),np.array([[32.,32.],[112.,112.]]))
        self.assertEqual(low.shape,(64,64,3))
        self.assertEqual(detail.shape,(56,96))
        self.assertTrue((detail==128).all())

    def test_gradient(self):
        x = torch.rand(2,3,64,64)
        model = PositionRestorer()
        base = torch.nn.functional.interpolate(x,scale_factor=2,mode="nearest")
        pred = model(x,base)
        loss = position_loss(pred,x,torch.zeros_like(grayscale_band(pred)))
        loss.backward()
        self.assertTrue(model.net[-2].weight.grad.abs().sum()>0)


if __name__=="__main__":
    unittest.main()
