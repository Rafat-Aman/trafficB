"""Multi-frame plate images (surveillance/fieldtest/plates.py): quality ranking, registration, fusion, outlier rejection,
motion-blur deconvolution, rectification, the pluggable reader, the id-switch detector, the harvester and the stage.
Synthetic plates, no model, no video.

    python -m unittest tests.test_fieldtest_plates -v
"""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance import anpr  # noqa: E402
from surveillance.fieldtest import plates as P  # noqa: E402
from surveillance.fieldtest.cache import Obj  # noqa: E402


def render_plate(w=400, h=200, number="12-3456"):
    """A plate-like picture: white board, black frame, two lines of text. Bigger than needed so tests can shrink it."""
    img = np.full((h, w, 3), 235, np.uint8)
    cv2.rectangle(img, (4, 4), (w - 5, h - 5), (20, 20, 20), 4)
    cv2.putText(img, "DHAKA METRO-GA", (int(0.07 * w), int(0.38 * h)), cv2.FONT_HERSHEY_DUPLEX, w / 330, (20, 20, 20), max(2, w // 200), cv2.LINE_AA)
    cv2.putText(img, number, (int(0.10 * w), int(0.82 * h)), cv2.FONT_HERSHEY_DUPLEX, w / 175, (20, 20, 20), max(3, w // 90), cv2.LINE_AA)
    return img


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse < 1e-9 else 10 * math.log10(255.0 ** 2 / mse)


def lowres_sample(hr, shift, rng, noise=0.0, blur=0.0, scale=3, box_jitter=1.0, f=0):
    """What a camera sees of the high-resolution plate `hr`: shifted by `shift` hi-res pixels, optionally blurred,
    averaged down by `scale` (so the shifts carry real sub-pixel information), plus sensor noise. The 'detector box'
    is the plate frame, jittered like a real detector's."""
    M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    im = cv2.warpAffine(hr, M, (hr.shape[1], hr.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    if blur:
        im = cv2.GaussianBlur(im, (0, 0), blur)
    lo = cv2.resize(im, (hr.shape[1] // scale, hr.shape[0] // scale), interpolation=cv2.INTER_AREA).astype(np.float32)
    lo = np.clip(lo + rng.normal(0, noise, lo.shape), 0, 255).astype(np.uint8)
    h, w = lo.shape[:2]
    j = lambda: float(rng.uniform(-box_jitter, box_jitter))
    box = (0.04 * w + shift[0] / scale + j(), 0.04 * h + shift[1] / scale + j(),
           0.96 * w + shift[0] / scale + j(), 0.96 * h + shift[1] / scale + j())
    sharp, score = P.quality(lo, box[2] - box[0])
    return P.Sample(f, f / 30.0, box, box[2] - box[0], sharp, score, 400.0, (0.0, 0.0), True, file=f"{f:04d}.png", img=lo)


class QualityTests(unittest.TestCase):
    def test_sharp_beats_blurred_at_the_same_width(self):
        hr = render_plate()
        sharp = cv2.resize(hr, (200, 100), interpolation=cv2.INTER_AREA)
        soft = cv2.GaussianBlur(sharp, (0, 0), 1.8)
        self.assertGreater(P.quality(sharp, 200)[1], P.quality(soft, 200)[1])
        self.assertGreater(P.sharpness(sharp), 1.3 * P.sharpness(soft))

    def test_wider_beats_narrower_when_equally_sharp(self):
        hr = render_plate()
        wide = cv2.resize(hr, (200, 100), interpolation=cv2.INTER_AREA)
        narrow = cv2.resize(hr, (100, 50), interpolation=cv2.INTER_AREA)
        self.assertGreater(P.quality(wide, 200)[1], P.quality(narrow, 100)[1])

    def test_noise_is_not_mistaken_for_sharpness(self):
        rng = np.random.default_rng(0)
        clean = cv2.resize(render_plate(), (200, 100), interpolation=cv2.INTER_AREA)
        soft = cv2.GaussianBlur(clean, (0, 0), 1.5)
        noisy_soft = np.clip(soft.astype(np.float32) + rng.normal(0, 6, soft.shape), 0, 255).astype(np.uint8)
        self.assertGreater(P.sharpness(clean), P.sharpness(noisy_soft))

    def test_velocity_from_track_history(self):
        hist = [(i / 15, 100 + 300 * i / 15, 500 - 90 * i / 15) for i in range(8)]
        vx, vy, ok = P.velocity(hist, hist[-1][0])
        self.assertTrue(ok)
        self.assertAlmostEqual(vx, 300, delta=1)
        self.assertAlmostEqual(vy, -90, delta=1)
        self.assertFalse(P.velocity(hist[:2], hist[1][0])[2])


class RegistrationFusionTests(unittest.TestCase):
    def setUp(self):
        self.hr = render_plate(480, 240)                      # "truth"; the samples are 3x smaller: 160x80, plate ~147 px
        self.rng = np.random.default_rng(3)
        self.shifts = [(0.0, 0.0), (2.5, -1.5), (-3.0, 2.0), (1.0, 3.5), (-1.5, -2.5), (4.0, 1.0), (-4.0, -1.0),
                       (3.0, -3.0), (-2.0, 4.0), (0.5, 2.5), (-3.5, 0.5), (2.0, 1.5)]      # in hi-res pixels

    def samples(self, noise=10.0, blur=0.8):
        return [lowres_sample(self.hr, s, self.rng, noise, blur, f=i) for i, s in enumerate(self.shifts)]

    def test_registration_recovers_the_shifts(self):
        ss = self.samples()
        ref = ss[0]
        Wg, Hg, u = P.grid_for(ref)
        self.assertEqual(u, 2.0)
        ref_up = cv2.resize(ref.img, (Wg, Hg), interpolation=cv2.INTER_CUBIC)
        T_ref = np.array([[1 / u, 0, 0.5 / u - 0.5], [0, 1 / u, 0.5 / u - 0.5], [0, 0, 1]])
        c = np.array([Wg / 2, Hg / 2, 1.0])
        for s, sh in list(zip(ss, self.shifts))[1:]:
            r = P.register(ref, ref_up, s, u)
            self.assertIsNotNone(r, f"shift {sh} did not register")
            d = (r.T @ c)[:2] / (r.T @ c)[2] - (T_ref @ c)[:2]       # sample pixels the same point moved by
            self.assertLess(abs(d[0] - sh[0] / 3), 0.35, sh)
            self.assertLess(abs(d[1] - sh[1] / 3), 0.35, sh)

    def test_registration_handles_a_small_perspective(self):
        ref = lowres_sample(self.hr, (0, 0), self.rng, 6, 0.8)
        s = lowres_sample(self.hr, (0, 0), self.rng, 6, 0.8, f=1)
        h, w = s.img.shape[:2]
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + np.float32([[1.5, 1.0], [-1.0, 2.0], [-1.5, -1.0], [1.0, -1.5]])      # a few pixels at the corners
        s.img = cv2.warpPerspective(s.img, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)
        Wg, Hg, u = P.grid_for(ref)
        r = P.register(ref, cv2.resize(ref.img, (Wg, Hg), interpolation=cv2.INTER_CUBIC), s, u)
        self.assertIsNotNone(r)
        gref = cv2.cvtColor(cv2.resize(ref.img, (Wg, Hg), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY).astype(np.float32)
        gw = cv2.cvtColor(np.clip(r.warped, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        core = (slice(Hg // 5, 4 * Hg // 5), slice(Wg // 6, 5 * Wg // 6))
        self.assertGreater(np.corrcoef(gref[core].ravel(), gw[core].ravel())[0, 1], 0.9)

    def test_a_different_plate_does_not_register(self):
        ref = lowres_sample(self.hr, (0, 0), self.rng, 6, 0.8)
        other = lowres_sample(render_plate(number="98-7654")[::-1, ::-1].copy(), (0, 0), self.rng, 6, 0.8, f=1)
        Wg, Hg, u = P.grid_for(ref)
        self.assertIsNone(P.register(ref, cv2.resize(ref.img, (Wg, Hg), interpolation=cv2.INTER_CUBIC), other, u))

    def fused_vs_single(self, noise, blur):
        ss = self.samples(noise=noise, blur=blur)
        regs, ref_up, rejected = P.register_all(ss)
        self.assertGreaterEqual(len(regs), 10, f"rejected {[(s.f, w) for s, w in rejected]}")
        fused = P.fuse(regs)
        Wg, Hg = ref_up.shape[1], ref_up.shape[0]
        sh = self.shifts[regs[0].s.f]                                   # the grid is the reference sample's view
        shifted = cv2.warpAffine(self.hr, np.float32([[1, 0, sh[0]], [0, 1, sh[1]]]), (480, 240), borderMode=cv2.BORDER_REPLICATE)
        truth = cv2.resize(shifted, (Wg, Hg), interpolation=cv2.INTER_AREA)
        best = ref_up                                                   # the best single sample, enlarged the usual way
        crop = (slice(Hg // 8, 7 * Hg // 8), slice(Wg // 10, 9 * Wg // 10))
        return psnr(fused[crop], truth[crop]), psnr(best[crop], truth[crop])

    def test_fusion_averages_noise_away(self):
        fused, single = self.fused_vs_single(noise=25.0, blur=0.8)
        self.assertGreater(fused, single + 2.5)

    def test_fusion_does_not_lose_detail_when_there_is_no_noise(self):
        # Registration error and interpolation must not cost more than ~1 dB against the best single sample when there
        # is nothing to average away (shift-and-add by interpolation does not create detail by itself).
        fused, single = self.fused_vs_single(noise=0.0, blur=0.0)
        self.assertGreater(fused, single - 1.0)

    def test_fusion_ignores_an_occluded_sample(self):
        ss = self.samples(noise=4.0, blur=0.8)
        ss[3].img = ss[3].img.copy()
        ss[3].img[10:40, 20:90] = 0                                     # a wiper blade across one frame
        regs, ref_up, _ = P.register_all(ss)
        fused = P.fuse(regs)
        self.assertGreater(float(fused[15:35, 30:80].mean()), 100)      # still white board there


class DeblurTests(unittest.TestCase):
    def setUp(self):
        self.img = cv2.resize(render_plate(), (240, 120), interpolation=cv2.INTER_AREA)

    def blurred(self, length, angle, noise=1.5, seed=0):
        k = P.motion_psf(length, angle)
        b = cv2.filter2D(self.img, -1, k, borderType=cv2.BORDER_REFLECT).astype(np.float32)
        b += np.random.default_rng(seed).normal(0, noise, b.shape)
        return np.clip(b, 0, 255).astype(np.uint8), k

    def test_psf_is_normalised_and_points_the_right_way(self):
        k = P.motion_psf(9, 0)
        self.assertAlmostEqual(float(k.sum()), 1.0, places=5)
        ys, xs = np.nonzero(k > 0.01)
        self.assertGreater(xs.max() - xs.min(), 6)
        self.assertLessEqual(ys.max() - ys.min(), 2)
        k45 = P.motion_psf(10, 45)
        ys, xs = np.nonzero(k45 > 0.01)
        self.assertGreater(np.corrcoef(xs, ys)[0, 1], 0.9)              # +angle goes down-right in image coordinates
        self.assertEqual(P.motion_psf(0.2, 30).max(), 1.0)

    def test_wiener_with_the_true_kernel_restores_the_image(self):
        for angle in (0, 30, 100):
            b, k = self.blurred(9, angle)
            out = P.wiener_deconvolve(b.astype(np.float32) / 255, k, 0.005)
            out = (out * 255).astype(np.uint8)
            self.assertGreater(psnr(out, self.img), psnr(b, self.img) + 3.0, angle)
            self.assertGreater(P.sharpness(out), P.sharpness(b), angle)

    def test_richardson_lucy_also_restores(self):
        b, k = self.blurred(7, 20)
        out = (P.richardson_lucy(b.astype(np.float32) / 255, k, 20) * 255).astype(np.uint8)
        self.assertGreater(psnr(out, self.img), psnr(b, self.img) + 2.0)

    def test_the_wrong_direction_is_worse_than_the_right_one(self):
        b, k = self.blurred(9, 0)
        good = P.deblur(b, k)
        bad = P.deblur(b, P.motion_psf(9, 90))
        self.assertGreater(psnr(good, self.img), psnr(bad, self.img))

    def test_blur_kernel_follows_velocity_and_exposure(self):
        ss = [lowres_sample(render_plate(480, 240), (0, 0), np.random.default_rng(i), 3, 0.5, f=i) for i in range(3)]
        for s in ss:
            s.vel, s.vel_ok = (600.0, 0.0), True                         # 20 px per frame at 30 fps
        regs, _, _ = P.register_all(ss)
        k0, L0, _ = P.blur_kernel(regs, 30.0, 0.0)
        self.assertIsNone(k0)
        self.assertEqual(P.grid_for(regs[0].s)[2], 2.0)
        k, L, ang = P.blur_kernel(regs, 30.0, 0.2)
        self.assertAlmostEqual(L, 600 / 30 * 0.2 * 2, delta=1.0)         # grid is 2x the sample
        self.assertLess(abs(ang), 10)
        for s in ss:
            s.vel_ok = False
        self.assertIsNone(P.blur_kernel(regs, 30.0, 0.2)[0])



class OutlierTests(unittest.TestCase):
    def setUp(self):
        self.hr = render_plate(480, 240)
        self.rng = np.random.default_rng(11)
        self.shifts = [(float(self.rng.uniform(-3, 3)), float(self.rng.uniform(-3, 3))) for _ in range(12)]

    def samples(self):
        return [lowres_sample(self.hr, sh, self.rng, 4.0, 0.8, f=2 * i) for i, sh in enumerate(self.shifts)]

    def test_an_occluded_frame_is_rejected(self):
        ss = self.samples()
        ss[5].img = ss[5].img.copy()
        ss[5].img[8:60, 20:110] = 20                                   # a hand / wiper over most of the plate
        stack = P.build_stack(ss)
        self.assertNotIn(ss[5].f, [r.s.f for r in stack.regs])
        self.assertGreaterEqual(len(stack.regs), 8)
        self.assertIn(ss[5].f, [s.f for s, _ in stack.rejected])

    def test_a_clean_stack_keeps_everything(self):
        stack = P.build_stack(self.samples())
        self.assertGreaterEqual(len(stack.regs), 11)

    def test_a_different_plate_is_rejected(self):
        ss = self.samples()
        other = lowres_sample(render_plate(480, 240, "98-7654"), self.shifts[2], self.rng, 4.0, 0.8, f=ss[2].f)
        ss[2] = other                                                  # the tracker glued another vehicle in
        stack = P.build_stack(ss)
        self.assertNotIn(other.f, [r.s.f for r in stack.regs])

    def test_best_frame_dropped_by_the_stack_is_flagged(self):
        ss = self.samples()
        for i in range(4):                                             # a majority of frames show another plate
            ss[i] = lowres_sample(render_plate(480, 240, "98-7654"), self.shifts[i], self.rng, 4.0, 0.8, f=ss[i].f)
        for s_ in ss[4:]:
            s_.score *= 0.2                                            # ... and the best frame is one of the minority
        ss[0].score *= 100
        res, images = P.analyse_track(ss[:], FakeOCR(), 30.0)
        self.assertIn("mixed_vehicles_suspected", res)
        self.assertEqual(res["mixed_vehicles_suspected"], not res["stack"]["best_frame_in_stack"])

    def test_second_pass_is_not_worse_than_the_first(self):
        ss = self.samples()
        s1, s2 = P.build_stack(ss, passes=1), P.build_stack(ss, passes=2)
        ref = s1.regs[0].s
        self.assertIs(s2.regs[0].s, ref)
        sh = self.shifts[ss.index(ref)]
        Wg, Hg = s1.fused.shape[1], s1.fused.shape[0]
        shifted = cv2.warpAffine(self.hr, np.float32([[1, 0, sh[0]], [0, 1, sh[1]]]), (480, 240), borderMode=cv2.BORDER_REPLICATE)
        truth = cv2.resize(shifted, (Wg, Hg), interpolation=cv2.INTER_AREA)
        crop = (slice(Hg // 8, 7 * Hg // 8), slice(Wg // 10, 9 * Wg // 10))
        self.assertGreater(psnr(s2.fused[crop], truth[crop]), psnr(s1.fused[crop], truth[crop]) - 0.3)


class ChooseDeblurTests(unittest.TestCase):
    def stack_of(self, length, angle, e_true=0.2, n=10, noise=2.0):
        hr = render_plate(480, 240)
        rng = np.random.default_rng(4)
        ss = []
        for i in range(n):
            sh = (float(rng.uniform(-3, 3)), float(rng.uniform(-3, 3)))
            M = np.float32([[1, 0, sh[0]], [0, 1, sh[1]]])
            im = cv2.resize(cv2.warpAffine(hr, M, (480, 240), borderMode=cv2.BORDER_REPLICATE), (160, 80), interpolation=cv2.INTER_AREA)
            im = cv2.filter2D(im, -1, P.motion_psf(length, angle), borderType=cv2.BORDER_REPLICATE)
            im = np.clip(im.astype(np.float32) + rng.normal(0, noise, im.shape), 0, 255).astype(np.uint8)
            box = (0.04 * 160 + sh[0] / 3, 0.04 * 80 + sh[1] / 3, 0.96 * 160 + sh[0] / 3, 0.96 * 80 + sh[1] / 3)
            sharp, score = P.quality(im, box[2] - box[0])
            vel = (length / e_true * 30 * math.cos(math.radians(angle)), length / e_true * 30 * math.sin(math.radians(angle)))
            ss.append(P.Sample(2 * i, i / 15.0, box, box[2] - box[0], sharp, score, 300.0, vel, True, file=f"{i}.png", img=im))
        return ss, hr

    def test_a_smeared_plate_is_deblurred_without_halos(self):
        # crisp synthetic text gains little on the sharpness scale, so the minimum gain is lowered for this picture only
        ss, hr = self.stack_of(2.0, 10.0, noise=1.5)
        st = P.build_stack(ss)
        old, P.DEBLUR_GAIN_MIN = P.DEBLUR_GAIN_MIN, 0.03
        try:
            img, info = P.choose_deblur(st.fused, st.regs, 30.0, "wiener", st.u)
        finally:
            P.DEBLUR_GAIN_MIN = old
        self.assertIsNotNone(img, info["tried"])
        self.assertTrue(info["applied"])
        self.assertAlmostEqual(info["exposure"], 0.2, delta=0.1)                 # the exposure the smear was made with
        self.assertGreater(P.sharpness(img), 1.03 * P.sharpness(st.fused))
        self.assertLessEqual(P.sharpness(img), P.SHARP_RATIO_MAX * P.sharpness(st.fused) + 1e-6)
        self.assertLessEqual(P.ringing(st.fused, img), P.RING_MAX)
        Wg, Hg = st.fused.shape[1], st.fused.shape[0]
        sh = None
        ref_f = st.regs[0].s.f
        # the grid is the reference frame's view: compare with the truth shifted like that frame (shifts are not stored; the
        # unshifted truth is within a few pixels and the comparison is only between the stack and its deblurred version)
        truth = cv2.resize(hr, (Wg, Hg), interpolation=cv2.INTER_AREA)
        crop = (slice(Hg // 6, 5 * Hg // 6), slice(Wg // 8, 7 * Wg // 8))
        self.assertGreater(psnr(img[crop], truth[crop]), psnr(st.fused[crop], truth[crop]) - 0.2)    # not worse than the stack

    def test_a_still_vehicle_has_no_motion_candidates(self):
        ss, _ = self.stack_of(2.0, 10.0)
        for s in ss:
            s.vel_ok = False
        st = P.build_stack(ss)
        _, info = P.choose_deblur(st.fused, st.regs, 30.0, "wiener", st.u)
        self.assertTrue(all(t["exposure"] == 0.0 for t in info["tried"]))

    def test_the_search_is_recorded_and_bounded(self):
        ss, _ = self.stack_of(4.0, 10.0)
        st = P.build_stack(ss)
        _, info = P.choose_deblur(st.fused, st.regs, 30.0, "wiener", st.u)
        self.assertLessEqual(len(info["tried"]), len(P.EXPOSURE_FRACTIONS) * len(P.ISO_SIGMAS))
        for t in info["tried"]:
            self.assertIn("ring", t)
            self.assertIn("noise_gain", t)

    def test_an_over_sharpened_candidate_is_never_chosen(self):
        ss, _ = self.stack_of(4.0, 10.0)
        st = P.build_stack(ss)
        img, info = P.choose_deblur(st.fused, st.regs, 30.0, "wiener", st.u)
        base = info["base_sharpness"]
        if info["applied"]:
            self.assertLessEqual(info["sharpness"], base * P.SHARP_RATIO_MAX + 1e-6)

    def test_ringing_and_noise_measures(self):
        img = cv2.resize(render_plate(480, 240), (240, 120), interpolation=cv2.INTER_AREA)
        soft = cv2.GaussianBlur(img, (0, 0), 1.5)
        over = P.deblur(soft, P.gaussian_psf(3.0), "wiener", amount=0.0, nsr=0.0005)      # absurdly strong
        mild = P.deblur(soft, P.gaussian_psf(1.0), "wiener", amount=0.0)
        self.assertGreater(P.ringing(soft, over), P.ringing(soft, mild))
        noisy = np.clip(img.astype(np.float32) + np.random.default_rng(0).normal(0, 6, img.shape), 0, 255).astype(np.uint8)
        self.assertAlmostEqual(P.noise_level(noisy), 6.0, delta=2.0)


class RectifyTests(unittest.TestCase):
    def scene(self, corners):
        """A plate pasted onto a dark body with a perspective. Returns (image, true quad, plate)."""
        plate = render_plate(480, 240)
        canvas = np.full((420, 680, 3), 55, np.uint8)
        src = np.float32([[0, 0], [480, 0], [480, 240], [0, 240]])
        dst = np.float32(corners)
        Hm = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(plate, Hm, (680, 420), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        mask = cv2.warpPerspective(np.full((240, 480), 255, np.uint8), Hm, (680, 420))
        canvas[mask > 0] = warped[mask > 0]
        return canvas, dst, plate

    def test_corners_found_and_plate_straightened(self):
        quad_true = [[120, 90], [560, 60], [590, 300], [90, 330]]            # a keystone and a few degrees of roll
        img, dst, plate = self.scene(quad_true)
        box = (dst[:, 0].min(), dst[:, 1].min(), dst[:, 0].max(), dst[:, 1].max())
        q = P.find_plate_quad(img, box)
        self.assertIsNotNone(q)
        self.assertLess(np.abs(np.asarray(q) - dst).max(), 8.0)
        out, H = P.rectify(img, q)
        self.assertIsNotNone(out)
        q = np.asarray(q)
        w = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
        h = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
        mx, my = P.PLATE_PAD_X * w, P.PLATE_PAD_Y * h
        self.assertAlmostEqual(out.shape[1], w + 2 * mx, delta=3)
        self.assertAlmostEqual(out.shape[0], h + 2 * my, delta=3)
        inner = out[int(my) + 6:int(my + h) - 6, int(mx) + 6:int(mx + w) - 6]
        ref = cv2.resize(plate, (int(w), int(h)), interpolation=cv2.INTER_AREA)[6:-6, 6:-6]
        ref = cv2.resize(ref, (inner.shape[1], inner.shape[0]), interpolation=cv2.INTER_AREA)
        g1, g2 = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
        a, b = g1 - g1.mean(), g2 - g2.mean()
        self.assertGreater(float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())), 0.75)   # same plate, upright

    def test_a_straight_plate_is_left_alone(self):
        img, dst, _ = self.scene([[100, 100], [580, 100], [580, 340], [100, 340]])
        box = (100, 100, 580, 340)
        q = P.find_plate_quad(img, box)
        self.assertIsNotNone(q)
        out, H = P.rectify(img, q)
        self.assertIsNone(out)                                              # nothing to straighten: no resampling blur

    def test_no_plate_no_quad(self):
        img = np.random.default_rng(0).integers(0, 255, (200, 300, 3), dtype=np.uint8)
        q = P.find_plate_quad(img, (60, 60, 240, 140))
        self.assertTrue(q is None or P.quad_ok(q, 180 * 80))

    def test_implausible_shapes_are_refused(self):
        sq = np.float32([[0, 0], [100, 0], [100, 100], [0, 100]])
        self.assertFalse(P.quad_ok(sq, 100 * 20))                            # far too big for the detector box
        bow = np.float32([[0, 0], [200, 0], [60, 50], [0, 100]])
        self.assertFalse(P.quad_ok(bow, 200 * 100))


class IdSwitchTests(unittest.TestCase):
    def reads(self, spec, conf=0.85, px=90):
        return [(f, t, conf, px) for f, t in spec]

    def test_two_consistent_groups_fire(self):
        reads = self.reads([(f, "DHAKA METRO-GA 12-3456") for f in range(0, 20, 4)] + [(f, "DHAKA METRO-GA 98-7012") for f in range(40, 60, 4)])
        out = P.detect_id_switch(reads)
        self.assertTrue(out["suspected"])
        self.assertTrue(out["temporally_separated"])
        self.assertEqual({g["number"] for g in out["groups"]}, {"123456", "987012"})

    def test_bangla_and_ascii_digits_are_the_same_number(self):
        self.assertEqual(P.digits_of("ঢাকা মেট্রো-গ ১২-৩৪৫৬"), "123456")
        reads = self.reads([(f, "12-3456") for f in range(0, 12, 4)] + [(f, "১২-৩৪৫৬") for f in range(12, 24, 4)])
        self.assertFalse(P.detect_id_switch(reads)["suspected"])

    def test_interleaved_groups_fire_but_are_not_called_temporal(self):
        reads = self.reads([(f, "12-3456" if f % 8 == 0 else "98-7012") for f in range(0, 60, 4)])
        out = P.detect_id_switch(reads)
        self.assertTrue(out["suspected"])
        self.assertFalse(out["temporally_separated"])

    def test_one_vehicle_with_misreads_does_not_fire(self):
        reads = self.reads([(f, "12-3456") for f in range(0, 20, 4)] + [(30, "12-3486"), (34, "12-3486")])
        self.assertFalse(P.detect_id_switch(reads)["suspected"])           # one digit different: a misread
        reads = self.reads([(f, "12-3456") for f in range(0, 20, 4)] + [(30, "98-7012")])
        self.assertFalse(P.detect_id_switch(reads)["suspected"])           # a single odd read is not a group

    def test_weak_or_tiny_reads_are_ignored(self):
        reads = self.reads([(f, "12-3456") for f in range(5)]) + self.reads([(f, "98-7012") for f in range(5, 10)], conf=0.3)
        reads += self.reads([(f, "55-5555") for f in range(10, 15)], px=30)
        self.assertFalse(P.detect_id_switch(reads)["suspected"])


class FakeOCR:
    """Reads the plate when it is clean enough (judged by the picture's noise), else returns nothing: a stand-in for
    a character model, loadable through opts["ocr"]."""
    label = "fake OCR"

    def read(self, image_bgr):
        conf = float(np.clip(1.25 - P.noise_level(image_bgr) / 8.0, 0.05, 0.95))
        return ("DHAKA METRO-GA 12-3456", conf) if conf >= 0.75 else (None, conf)


class OCRPluginTests(unittest.TestCase):
    def test_default_is_the_old_model_adapter_and_spec_loads_another(self):
        class FakeModels:
            def read_plate(self, img, px):
                return anpr.PlateRead(city="Dhaka", letter="go", digits=list("123456"), digit_conf=[0.9] * 6, plate_px=px)
        d = P.load_ocr(None, FakeModels())
        self.assertIsInstance(d, P.OldModelOCR)
        text, conf = d.read(np.zeros((40, 80, 3), np.uint8))
        self.assertIn("12-3456", text)
        self.assertAlmostEqual(conf, 0.9)
        self.assertIn("OLD", d.label)
        other = P.load_ocr("tests.test_fieldtest_plates:FakeOCR")
        self.assertIsInstance(other, FakeOCR)
        with self.assertRaises(TypeError):
            P.load_ocr("tests.test_fieldtest_plates:Obj")                  # a class without read()

    def test_incomplete_number_gives_no_text(self):
        class FakeModels:
            def read_plate(self, img, px):
                return anpr.PlateRead(digits=list("1234"), digit_conf=[0.9] * 4, plate_px=px)
        text, conf = P.OldModelOCR(FakeModels()).read(np.zeros((40, 80, 3), np.uint8))
        self.assertIsNone(text)


class AnalyseTrackTests(unittest.TestCase):
    def setUp(self):
        self.hr = render_plate(480, 240)
        self.rng = np.random.default_rng(5)
        self.shifts = [(float(self.rng.uniform(-3, 3)), float(self.rng.uniform(-3, 3))) for _ in range(14)]

    def track(self, noise):
        ss = [lowres_sample(self.hr, sh, self.rng, noise, 0.8, scale=3, f=2 * i) for i, sh in enumerate(self.shifts)]
        for s in ss:
            s.px = 130.0
            s.veh_h = 300 + s.f
            s.crop_xy = (1000, 2000)
        return ss

    def test_outputs_and_metadata(self):
        res, images = P.analyse_track(self.track(14.0), FakeOCR(), 30.0)
        self.assertEqual(set(images) & {"raw", "fused", "final"}, {"raw", "fused", "final"})
        st = res["stack"]
        self.assertGreaterEqual(st["frames_stacked"], 10)
        self.assertEqual(st["frames_stacked"], len(st["frames_used"]))
        self.assertEqual(res["sharpness"].keys() >= {"raw", "fused", "final"}, True)
        self.assertGreater(res["source_plate_px"], 100)
        self.assertEqual(len(res["quad"]), 4) if res["quad"] else None
        self.assertEqual(res["ocr_old"]["label"], "fake OCR")
        for k in ("raw", "fused", "final"):
            self.assertIn("confidence", res["ocr_old"][k])
        json.dumps(res)                                                  # everything must serialise
        sheet = P.contact_sheet(7, "Car", {**res, "cls": "Car"}, images)
        self.assertEqual(sheet.ndim, 3)

    def test_noisy_frames_read_after_stacking_but_not_alone(self):
        ss = self.track(14.0)
        self.assertTrue(all(FakeOCR().read(s.img)[0] is None for s in ss))
        res, _ = P.analyse_track(ss, FakeOCR(), 30.0)
        self.assertIsNone(res["ocr_old"]["raw"]["text"])
        self.assertIsNotNone(res["ocr_old"]["fused"]["text"])
        self.assertEqual(res["final"]["status"], "read")      # a reader other than the old model: read / conflict / unreadable
        self.assertIn("OLD", P.OldModelOCR.label)

    def test_raw_is_the_untouched_best_frame(self):
        ss = self.track(6.0)
        res, images = P.analyse_track(ss, FakeOCR(), 30.0)
        best = max(ss, key=lambda s: s.score)
        self.assertTrue(np.array_equal(images["raw"], best.img))
        self.assertEqual(res["raw_frame"], best.f)

    def test_quad_is_in_source_pixels(self):
        ss = self.track(4.0)
        res, _ = P.analyse_track(ss, FakeOCR(), 30.0)
        if res["quad"] is not None:
            xs = [p[0] for p in res["quad"]]
            ys = [p[1] for p in res["quad"]]
            self.assertTrue(all(990 < x < 1200 for x in xs), xs)               # crop_xy (1000, 2000) + a 160x80 crop
            self.assertTrue(all(1990 < y < 2100 for y in ys), ys)

    def test_a_glued_track_is_flagged(self):
        ss = self.track(2.0)
        class Switching(FakeOCR):
            n = 0
            def read(self, img):
                type(self).n += 1
                t, c = super().read(img)
                return (("DHAKA METRO-GA 98-7012" if type(self).n > 8 else t), c)
        res, _ = P.analyse_track(ss, Switching(), 30.0)
        self.assertTrue(res["id_switch_suspected"])


class FakeModels:
    """Detector stand-in: the plate is the lower middle of every vehicle crop. Records what it was given."""

    def __init__(self):
        self.crops = []

    def detect(self, crop):
        self.crops.append(crop)
        h, w = crop.shape[:2]
        return 0.30 * w, 0.70 * h, 0.70 * w, 0.85 * h, 0.9


class HarvesterTests(unittest.TestCase):
    def run_harvest(self, objs_for, n=60, size=(1200, 800), k_keep=P.K_KEEP, budget=P.DISK_BUDGET):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        models = FakeModels()
        h = P.PlateHarvester(models=models, k_keep=k_keep, disk_budget=budget)
        h.start({"fps": 30.0}, Path(tmp.name))
        rng = np.random.default_rng(0)
        frame = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
        frame.flags.writeable = False
        for i in range(n):
            h.on_frame(frame, i * 2, i * 2 / 30.0, objs_for(i))
            h.jobs.join()                              # a real pass (8K decode) is slower than the worker
        h.finish()
        return h, models, Path(tmp.name) / "plates"

    def car(self, i, tid=1, cls="Car"):
        w = 300 + 4 * i                               # approaching: growing
        return Obj(tid, cls, 0.9, (100 + 5 * i, 100, 100 + 5 * i + w, 100 + 0.7 * w))

    def test_samples_metadata_and_cap(self):
        h, models, out = self.run_harvest(lambda i: [self.car(i), self.car(i, 2, "Rickshaw")])
        idx = json.loads((out / "samples" / "1" / "index.json").read_text())
        self.assertEqual(idx["cls"], "Car")
        self.assertLessEqual(len(idx["samples"]), P.K_KEEP)
        self.assertGreater(len(idx["samples"]), 5)
        self.assertFalse((out / "samples" / "2").exists())               # a rickshaw is not harvested
        s = idx["samples"][-1]
        self.assertTrue(all(k in s for k in ("f", "t", "plate_box", "veh_box", "plate_px", "sharp", "vel", "file", "crop_xy")))
        self.assertGreater(s["vel"][0], 100)                              # moving right at ~300 px/s
        files = sorted(p.name for p in (out / "samples" / "1").glob("*.png"))
        self.assertEqual(files, sorted(m["file"] for m in idx["samples"]))     # evicted samples are gone from disk
        img = cv2.imread(str(out / "samples" / "1" / s["file"]))
        self.assertGreater(img.shape[1], s["plate_px"])                   # the crop carries the production margin
        summary = json.loads((out / "harvest.json").read_text())
        self.assertEqual(summary["tracks_with_samples"], 1)

    def test_samples_load_back_for_the_stage(self):
        h, models, out = self.run_harvest(lambda i: [self.car(i)])
        cache = out.parent
        samples, cls = P.load_track_samples(cache, 1)
        self.assertEqual(cls, "Car")
        self.assertTrue(samples)
        self.assertTrue(all(s.img is not None and s.img.shape[1] > s.px for s in samples))

    def test_full_resolution_is_kept(self):
        h, models, out = self.run_harvest(lambda i: [self.car(i)])
        idx = json.loads((out / "samples" / "1" / "index.json").read_text())
        widest = max(m["plate_px"] for m in idx["samples"])
        self.assertAlmostEqual(widest, 0.4 * max(o.box[2] - o.box[0] for o in [self.car(i) for i in range(60)]) * 1.08, delta=40)

    def test_the_big_frame_is_never_kept(self):
        h, models, out = self.run_harvest(lambda i: [self.car(i)], size=(1000, 700))
        # a crop that spans the whole frame width is contiguous: it must still be a copy, not a view of the frame
        self.assertTrue(models.crops)
        self.assertTrue(all(c.base is None for c in models.crops))

    def test_largest_vehicles_are_protected_and_budget_shrinks_k(self):
        h, models, out = self.run_harvest(lambda i: [self.car(i)], k_keep=8)
        idx = json.loads((out / "samples" / "1" / "index.json").read_text())
        heights = sorted((m["veh_h"] for m in idx["samples"]), reverse=True)
        self.assertEqual(len(idx["samples"]), 8)
        self.assertGreaterEqual(heights[0], 0.7 * (300 + 4 * 55))         # the closest views are among those kept
        h2, _, out2 = self.run_harvest(lambda i: [self.car(i)], budget=1)
        idx2 = json.loads((out2 / "samples" / "1" / "index.json").read_text())
        self.assertLessEqual(len(idx2["samples"]), P.K_OVER_BUDGET)

    def test_small_or_far_vehicles_are_skipped_and_throttled(self):
        h, models, out = self.run_harvest(lambda i: [Obj(5, "Car", 0.9, (10, 10, 10 + 60, 10 + 40))])
        self.assertFalse(models.crops)
        h, models, out = self.run_harvest(lambda i: [Obj(5, "Car", 0.9, (10, 10, 10 + 200, 10 + 120))], n=60)
        # 60 frames at 15 fps = 4 s, 0.5 s apart for a 200 px vehicle: about 8 looks, not 60
        self.assertLessEqual(len(models.crops), 10)

    def test_a_slow_worker_slows_the_pass_instead_of_losing_looks(self):
        """Results must not depend on decode speed: a full queue makes on_frame wait, nothing is dropped."""
        import time as _t

        class Slow(FakeModels):
            def detect(self, crop):
                _t.sleep(0.01)
                return super().detect(crop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        h = P.PlateHarvester(models=Slow())
        h.start({"fps": 30.0}, Path(tmp.name))
        frame = np.zeros((800, 1200, 3), np.uint8)
        for i in range(60):                                               # no join: the queue fills
            h.on_frame(frame, i * 2, i * 2 / 30.0, [self.car(i)])
        h.finish()
        self.assertEqual(h.stats["dropped_jobs"], 0)
        self.assertEqual(len(h.models.crops), h.stats["jobs"])

    def test_on_frame_survives_a_dead_worker_by_reporting_it(self):
        class Broken(FakeModels):
            def detect(self, crop):
                raise RuntimeError("boom")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        h = P.PlateHarvester(models=Broken())
        h.start({"fps": 30.0}, Path(tmp.name))
        frame = np.zeros((800, 1200, 3), np.uint8)
        h.on_frame(frame, 0, 0.0, [self.car(0)])
        h.jobs.join()
        with self.assertRaises(RuntimeError):
            h.on_frame(frame, 2, 2 / 30.0, [self.car(1)])


class StageTests(unittest.TestCase):
    """run() on a small fake cache: the files and the JSON the other stages and the team read."""

    def make_cache(self, tmp):
        cache = Path(tmp)
        (cache / "plates" / "samples" / "7").mkdir(parents=True)
        hr = render_plate(480, 240)
        rng = np.random.default_rng(2)
        metas = []
        for i in range(10):
            s = lowres_sample(hr, (float(rng.uniform(-3, 3)), float(rng.uniform(-3, 3))), rng, 10.0, 0.8, f=2 * i)
            s.px, s.veh_h, s.crop_xy, s.plate_box, s.veh_box = 130.0, 300.0 + i, (500, 600), (0, 0, 1, 1), (0, 0, 2, 2)
            cv2.imwrite(str(cache / "plates" / "samples" / "7" / s.file), s.img)
            metas.append(s.meta())
        (cache / "plates" / "samples" / "7" / "index.json").write_text(json.dumps({"tid": 7, "cls": "Car", "samples": metas}))
        (cache / "meta.json").write_text(json.dumps({"video": "x.mp4", "width": 4000, "height": 3000, "fps": 30.0, "n_frames": 40,
                                                     "rotation": 0, "step": 2, "version": 1}))
        with open(cache / "tracks.jsonl", "w") as fh:
            for f in range(0, 20, 2):
                fh.write(json.dumps({"f": f, "t": f / 30, "objs": [[7, "Car", 0.9, 500, 600, 900, 900], [8, "Rickshaw", 0.9, 10, 10, 90, 90]]}) + "\n")
        return cache

    def test_files_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = self.make_cache(tmp)
            summary = P.run(cache, {"ocr": "tests.test_fieldtest_plates:FakeOCR"})
            out = cache / "plates"
            data = json.loads((out / "plates.json").read_text())
            self.assertEqual(list(data), ["7"])                           # the rickshaw is not a plate carrier
            r = data["7"]
            for k in ("raw", "fused", "final"):
                img = cv2.imread(str(out / "best" / f"7_{k}.png"), cv2.IMREAD_UNCHANGED)
                self.assertIsNotNone(img)
                self.assertEqual(r["images"][k], f"plates/best/7_{k}.png")
            self.assertTrue((out / "sheets" / "7.jpg").exists())
            self.assertGreater(cv2.imread(str(out / "best" / "7_final.png")).shape[1], cv2.imread(str(out / "best" / "7_raw.png")).shape[1] - 1)
            self.assertEqual(r["final"]["image"], "plates/best/7_final.png")
            self.assertIn(r["final"]["status"], ("read", "conflict", "unreadable"))
            for k in ("stack", "sharpness", "source_plate_px", "quad", "ocr_old", "rectify", "deblur", "id_switch_suspected"):
                self.assertIn(k, r)
            self.assertEqual(summary["tracks_with_samples"], 1)
            self.assertEqual(summary["tracks_motorised"], 1)
            self.assertIn("old_model_reads", summary)
            # the raw file is exactly the stored best sample
            best = max((json.loads((out / "samples" / "7" / "index.json").read_text())["samples"]), key=lambda m: m["score"])
            self.assertTrue(np.array_equal(cv2.imread(str(out / "best" / "7_raw.png")), cv2.imread(str(out / "samples" / "7" / best["file"]))))


class SummaryTests(unittest.TestCase):
    def test_counts(self):
        def rec(raw, final, stacked=5, applied=False, rectified=False, idsw=False):
            return {"ocr_old": {"raw": {"text": raw, "confidence": 0.9}, "final": {"text": final, "confidence": 0.9}},
                    "stack": {"frames_stacked": stacked}, "sharpness": {"raw": 1.0, "final": 1.2},
                    "deblur": {"applied": applied}, "rectify": {"applied": rectified, "found": rectified},
                    "id_switch_suspected": idsw}
        res = {"1": rec("12-3456", "12-3456"), "2": rec(None, "11-2233", applied=True), "3": rec("12-3456", None, rectified=True),
               "4": rec(None, None, stacked=1, idsw=True)}
        s = P.summarize(res, 9)
        self.assertEqual(s["old_model_reads"]["raw"], 2)
        self.assertEqual(s["old_model_reads"]["final"], 2)
        self.assertEqual(s["old_model_reads"]["either"], 3)
        self.assertEqual(s["old_model_reads"]["only_final"], ["2"])
        self.assertEqual(s["tracks_stacked"], 3)
        self.assertEqual(s["deblur_applied"], ["2"])
        self.assertEqual(s["rectified"], ["3"])
        self.assertEqual(s["id_switch_suspected"], ["4"])
        self.assertAlmostEqual(s["sharpness_gain_median"], 1.2)


if __name__ == "__main__":
    unittest.main()
