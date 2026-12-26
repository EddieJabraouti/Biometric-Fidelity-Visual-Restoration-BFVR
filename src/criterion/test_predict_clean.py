"""Checks for the penalty, context and clean-prediction ablations."""
import unittest

import torch

from src.criterion.benchmark import diversity_loss, siamese_loss
from src.criterion.geometry import change, matching_shift, shift_eyes, shifted_views
from src.upscale.encode_decode import EyeEncoder, eye_cells, eye_input
from src.upscale.predict_clean import (
    ARMS, ArmModel, Moments, arm_input, arm_loss, choose_cover, clean_prediction, cover_pixels, geometry_loss, gray_face,
    prediction_report, training_shift,
)
from src.preprocessing.clean_process import CHALLENGES


class PredictCleanTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.net = EyeEncoder().net
        self.gray = torch.rand(20,1,64,64)          # Four frames, five views.

    def test_reference_arms_match_existing_encoder(self):
        x = torch.rand(4,3,64,64)
        encoder = EyeEncoder()
        encoder.net.load_state_dict(self.net.state_dict())
        for name,full in (("siamese",True),("strip",False)):
            band = arm_input(gray_face(x),ARMS[name])
            torch.testing.assert_close(band,eye_input(x,full))
            z = encoder(band)
            torch.testing.assert_close(ArmModel(ARMS[name],self.net)(band),eye_cells(z) if full else z)

    def test_masked_arms_ignore_surroundings_only_with_strip_scale(self):
        changed = self.gray.clone()
        changed[:,:,45:] = 0
        for name,same in (("masked_strip_eyes",True),("masked_face_eyes",False),("visible_strip_grid",False)):
            model = ArmModel(ARMS[name],self.net)
            a,b = [model(arm_input(g,ARMS[name])) for g in (self.gray,changed)]
            self.assertEqual(torch.allclose(a,b),same)

    def test_zero_penalties_leave_only_agreement(self):
        frozen = torch.randn(1,1,16,7,12).expand(5,6,-1,-1,-1)
        self.assertLess(siamese_loss(frozen,0,0).item(),1e-10)
        self.assertGreater(siamese_loss(frozen).item(),1)

    def test_every_arm_trains(self):
        for name,arm in ARMS.items():
            if arm.kind=="fixed":
                continue
            model = ArmModel(arm,self.net)
            arm_loss(model,arm_input(self.gray,arm),4,arm_input(self.gray[:4].roll(1,3),arm),
                     choose_cover(8,arm.cover or "part",torch.Generator().manual_seed(1))).backward()
            for p in model.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(p.grad.abs().sum().item(),0,name)

    def test_jepa_predicts_the_clean_latent_with_one_encoder(self):
        arm = ARMS["jepa"]
        model = ArmModel(arm,self.net)
        inputs = arm_input(self.gray,arm)
        z,estimate = model.predict_clean(inputs)
        torch.testing.assert_close(z,model(inputs))
        target = z[:4].repeat(4,1,1,1)
        expected = (estimate[4:]-target).square().mean()+diversity_loss(z.reshape(5,4,16,7,12).mean(0))
        torch.testing.assert_close(arm_loss(model,inputs,4),expected)
        # Gradients reach the encoder through both the clean and the degraded views.
        inputs.requires_grad_()
        arm_loss(model,inputs,4).backward()
        self.assertTrue((inputs.grad.flatten(1).abs().sum(1)>0).all())

    def test_clean_prediction_measures_gap_to_the_real_clean_latent(self):
        target = torch.randn(16,1344)
        noise = torch.randn_like(target)
        clean = {"jepa":target,"jepa+predictor":target+9}    # The target is the encoder output.
        scores = clean_prediction(clean,{"jepa":target+noise,"jepa+predictor":target+.5*noise})
        torch.testing.assert_close(scores["after"],scores["before"]/4)
        self.assertTrue((scores["other"]>scores["after"]).all())
        data = {f"jepa_prediction/{k}_{c}":v.numpy() for k,v in scores.items() for c in CHALLENGES}
        report = prediction_report(data,["a","a","b","c"]*4)
        self.assertAlmostEqual(report["all"]["gap_closed"],.75,places=5)

    def test_siamese_jepa_adds_agreement_to_the_jepa_loss(self):
        model = ArmModel(ARMS["siamese_jepa"],self.net)
        inputs = arm_input(self.gray,model.arm)
        z,estimate = [v.reshape(5,4,16,7,12) for v in model.predict_clean(inputs)]
        pairs = torch.stack([(z[i]-z[j]).square().mean() for i in range(5) for j in range(i)]).mean()
        expected = pairs+(estimate[1:]-z[:1]).square().mean()+diversity_loss(z.mean(0))
        torch.testing.assert_close(arm_loss(model,inputs,4),expected)

    def test_only_the_face_predictor_reads_distant_cells(self):
        z = torch.randn(2,16,16,16)
        changed = z.clone()
        changed[:,:,13:] = 0          # Chin rows, beyond the reach of a 3 by 3 view of the eye cells.
        for name,same in (("jepa",True),("jepa_face",False)):
            predictor = ArmModel(ARMS[name],self.net).predictor
            a,b = [eye_cells(predictor(v)) for v in (z,changed)]
            self.assertEqual(torch.allclose(a,b,atol=1e-6),same)

    def test_jepa_arms_share_their_starting_weights(self):
        models = []
        for name in ("jepa","jepa_face"):
            torch.manual_seed(5)
            models.append(ArmModel(ARMS[name],self.net))
        for i,j in ((0,0),(2,3)):
            torch.testing.assert_close(models[0].predictor[i].weight,models[1].predictor[j].weight)

    def test_eye_shift_moves_only_the_patches_along_the_requested_axis(self):
        mask = torch.zeros(4,1,64,64)
        mask[:,:,20:30,20:30] = 1
        gray,size = self.gray[:4],torch.tensor([1.,-1.,2.,-2.])
        for axis,dim in (("horizontal",2),("vertical",1)):
            moved = shift_eyes(gray,mask,size,axis)
            for k,n in enumerate(size.int().tolist()):
                torch.testing.assert_close(moved[k,:,20:30,20:30],gray[k].roll(n,dim)[:,20:30,20:30])
            torch.testing.assert_close(moved*(1-mask),gray*(1-mask))

    def test_geometry_ratio_cannot_be_improved_by_shrinking_features(self):
        clean,shifted,noisy = torch.randn(3,8,50)
        ratio = change(shifted,clean)/change(noisy,clean)
        torch.testing.assert_close(change(.01*shifted,.01*clean)/change(.01*noisy,.01*clean),ratio)

    def test_geometry_loss_is_zero_only_when_shifts_exceed_noise(self):
        clean = torch.randn(1,4,16,7,12)
        step = torch.randn(3,4,16,7,12)
        step = step/step.square().mean((2,3,4),keepdim=True).sqrt()
        far,near = clean+.4*step[:1],clean+.1*step[:1]
        noisy = clean+.2*step[1:]
        self.assertEqual(geometry_loss(clean,noisy,far).item(),0)
        self.assertAlmostEqual(geometry_loss(clean,noisy,near).item(),float(torch.tensor(2.).log()),places=3)
        self.assertAlmostEqual(geometry_loss(9*clean,9*noisy,9*near).item(),float(torch.tensor(2.).log()),places=3)

    def test_geometry_and_pull_leave_the_other_losses_unchanged(self):
        inputs,shifted = arm_input(self.gray,ARMS["siamese"]),arm_input(self.gray[:4].roll(1,3),ARMS["siamese"])
        for plain,name in (("siamese","siamese_geo1"),("siamese_jepa","siamese_jepa_geo1")):
            torch.manual_seed(5)
            a = ArmModel(ARMS[plain],self.net)
            torch.manual_seed(5)
            b = ArmModel(ARMS[name],self.net)
            read = (lambda v:b(v)) if plain=="siamese" else (lambda v:b.predict_clean(v)[1])
            views = read(torch.cat([inputs,shifted])).reshape(6,4,16,7,12)
            extra = geometry_loss(views[:1],views[1:5],views[5:])
            self.assertGreater(extra.item(),0)
            torch.testing.assert_close(arm_loss(b,inputs,4,shifted),arm_loss(a,inputs,4)+extra)
        z = ArmModel(ARMS["siamese"],self.net)(inputs).reshape(5,4,16,7,12)
        torch.testing.assert_close(arm_loss(ArmModel(ARMS["siamese_pull4"],self.net),inputs,4),
                                   4*siamese_loss(z,0,0)+diversity_loss(z.mean(0)))

    def test_training_and_test_shifts_only_touch_the_eyes(self):
        mask = torch.zeros(4,1,64,64)
        mask[:,:,20:30,20:30] = 1
        gray,rng = self.gray[:4],torch.Generator().manual_seed(1)
        moved = [training_shift(gray,mask,rng)]+[v for p in shifted_views(gray,mask,rng).values() for v in p]
        for view in moved:
            if view is not None:
                torch.testing.assert_close(view*(1-mask),gray*(1-mask))
                self.assertFalse(torch.allclose(view,gray))

    def test_matching_shift_reads_the_response_curve(self):
        curve = [.1,.2,.4,.8,1.,1.1]                     # Responses at .25, .5, 1, 2, 3 and 4 pixels.
        self.assertAlmostEqual(matching_shift(.4,curve),1)
        self.assertAlmostEqual(matching_shift(.6,curve),1.5)
        self.assertEqual(matching_shift(2,curve),float("inf"))

    def test_covers_hide_half_or_all_of_the_eye_cells_and_nothing_else(self):
        rng = torch.Generator().manual_seed(2)
        part,full = [choose_cover(400,k,rng) for k in ("part","full")]
        for h in (part,full):
            self.assertEqual(h.sum(),eye_cells(h).sum())
        self.assertTrue(eye_cells(full).all())
        share = eye_cells(part).float().mean((1,2,3))
        self.assertAlmostEqual(share.mean().item(),.5,places=1)
        self.assertGreater(share.min().item(),.4)
        self.assertLess(share.max().item(),.6)
        self.assertGreater(len(torch.unique(part.flatten(1),dim=0)),390)

    def test_filled_prediction_cannot_see_hidden_pixels(self):
        for name in ("part","full"):
            model = ArmModel(ARMS["siamese_jepa_"+name],self.net)
            x = arm_input(self.gray[:4],model.arm)
            hidden = choose_cover(4,name,torch.Generator().manual_seed(3))
            blank = cover_pixels(torch.ones_like(x),hidden)==0
            self.assertEqual(blank.sum(),16*hidden.sum())
            torch.testing.assert_close(model.fill_in(torch.where(blank,9.,x),hidden),model.fill_in(x,hidden))
            self.assertFalse(torch.allclose(model.fill_in(torch.where(blank,x,9*x),hidden),model.fill_in(x,hidden)))

    def test_covering_changes_only_the_first_two_predictions(self):
        hidden = choose_cover(8,"part",torch.Generator().manual_seed(4))
        model = ArmModel(ARMS["siamese_jepa_part"],self.net)
        inputs = arm_input(self.gray,model.arm)
        z,estimate = [v.reshape(5,4,16,7,12) for v in model.predict_clean(inputs)]
        filled = model.fill_in(inputs[4:12],hidden).reshape(2,4,16,7,12)
        expected = ((torch.cat([filled,estimate[3:]])-z[:1]).square().mean()+siamese_loss(z,0,0)
                    +diversity_loss(z.mean(0)))
        torch.testing.assert_close(arm_loss(model,inputs,4,hidden=hidden),expected)

    def test_ridge_moments_match_direct_solution(self):
        x,noise = torch.randn(400,6).double(),torch.randn(400,3).double()*.01
        w = torch.randn(6,3).double()
        y = x@w+2+noise
        stats = Moments()
        for a,b in zip(x.split(90),y.split(90)):
            stats.add(a,b)
        fit,b = stats.fit(1e-9)
        torch.testing.assert_close(fit,w,atol=.01,rtol=0)
        self.assertAlmostEqual(stats.error(fit,b),(x@fit+b-y).square().sum(1).mean().item(),places=8)


if __name__=="__main__":
    unittest.main()
