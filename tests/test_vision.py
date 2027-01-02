import json
import unittest
from dataclasses import replace
from enum import Enum
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from realman_rl_simtoreal.hardware import HardwareTimeout
from realman_rl_simtoreal.hardware.camera import RealSenseCamera
from realman_rl_simtoreal.vision import OrangeCubeDetector, RgbdFrame, VisualTracker, backproject, orange_mask


def synthetic_cube(center=(0.04, 0, 0.05), timestamp=0.0, occlude=False, tilt_rad=0.0):
    """Analytical RGB-D ray/box rendering; truth is fixture generation only."""
    w, h = 160, 120
    f = 200.0
    intrinsic = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    pose = np.eye(4)
    pose[:3, :3] = np.diag([1.0, -1.0, -1.0])
    pose[:3, 3] = [0.02, 0.04, 0.3]
    v, u = np.mgrid[:h, :w]
    rays = np.stack([(u - intrinsic[0, 2]) / f, (v - intrinsic[1, 2]) / f, np.ones((h, w))], axis=-1) @ pose[:3, :3].T
    origin = pose[:3, 3]
    c, s = np.cos(tilt_rad), np.sin(tilt_rad)
    rotation = np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])
    local_origin = (origin - center) @ rotation
    local_rays = rays @ rotation
    with np.errstate(divide='ignore', invalid='ignore'):
        lower = (-0.01 - local_origin) / local_rays
        upper = (0.01 - local_origin) / local_rays
    near = np.minimum(lower, upper).max(axis=-1)
    far = np.maximum(lower, upper).min(axis=-1)
    hit = (far >= near) & (near > 0)
    rgb = np.full((h, w, 3), [122, 82, 46], dtype=np.uint8)
    rgb[hit] = [230, 89, 25]
    depth = np.full((h, w), 2.0, dtype=np.float32)
    depth[hit] = near[hit]
    if occlude:
        positions = origin + rays * depth[..., None]
        hidden = hit & (positions[..., 0] > center[0] + 0.001)
        rgb[hidden] = [150, 150, 150]
        depth[hidden] = 0.15
    return RgbdFrame(rgb, depth, intrinsic, pose, timestamp)


def oblique_sides(tilt_deg, distance, yaw_deg):
    """同色顶面和侧壁，用相机射线与两个实体长方体的交点生成深度。"""
    from realman_rl_simtoreal.control import rotation_matrix

    k = np.array([[605., 0., 160.], [0., 605., 100.], [0., 0., 1.]])
    mid = np.array([.21, -.12, .0012])
    pose = np.eye(4)
    pose[:3, :3] = rotation_matrix([np.deg2rad(tilt_deg), 0., 0.]) @ np.diag([1., -1., -1.])
    origin = pose[:3, 3] = mid - distance * pose[:3, 2]
    v, u = np.mgrid[:200, :320]
    rays = np.stack([u, v, np.ones_like(u)], axis=-1) @ np.linalg.inv(k).T @ pose[:3, :3].T
    depth = (mid[2] - .041 - origin[2]) / rays[..., 2]
    rgb = np.zeros((*depth.shape, 3), np.uint8)
    axes = rotation_matrix([0., 0., np.deg2rad(yaw_deg)])
    half = np.array([.022, .022, .0205])
    centers = []
    for sign, color in ((-1, [162, 145, 45]), (1, [0, 74, 151])):
        center = mid + axes @ [sign * .0345, 0., -.0205]
        centers.append(center)
        offset = (center - origin) @ axes
        with np.errstate(divide='ignore'):
            a, b = (offset - half) / (rays @ axes), (offset + half) / (rays @ axes)
        near, far = np.minimum(a, b).max(axis=-1), np.maximum(a, b).min(axis=-1)
        hit = (near < far) & (near > 0) & (near < depth)
        depth[hit], rgb[hit] = near[hit], color
    return RgbdFrame(rgb, depth, k, pose, 1.), np.array(centers)


class RgbdPerceptionTests(unittest.TestCase):
    def test_insertion_relative_height_and_physical_projection(self):
        from realman_rl_simtoreal.insertion import locate_sides
        from realman_rl_simtoreal.preflight import InsertionSite, fuse_sides

        site = InsertionSite()
        g = site.geometry
        for tilt, distance, yaw in ((15, .77, 0), (30, .45, 90), (-20, .65, -25), (10, 1.4, 0)):
            image, centers = oblique_sides(tilt, distance, yaw)
            samples = []
            for bias in (-.014, .014):
                with self.subTest(tilt=tilt, distance=distance, bias=bias):
                    # 两次观测的相机深度偏差相反，物理顶面、RGB 边缘及相机位姿不变。
                    noisy = replace(image, depth_m=image.depth_m + bias)
                    details = []
                    sides = locate_sides(noisy, g.edge, site.table + g.height, site.vision['side_hsv'],
                                         height=g.height, local_table=True, diagnostics=details)
                    for side, center, (_, stats) in zip(sides, centers, details):
                        self.assertIsNotNone(side, stats)
                        point, angle, _ = side
                        self.assertLess(np.linalg.norm(point[:2] - center[:2]), .001)
                        self.assertLess(abs((np.rad2deg(angle) - yaw + 45) % 90 - 45), 1.)
                        self.assertGreater(abs(point[2] - center[2]), .010)
                        if distance == 1.4:
                            self.assertLess(stats['top_px'], 500)
                    samples.append(sides)
            frame, estimate, _, report = fuse_sides(site, samples * 6)
            self.assertEqual(report['valid_frames'], 12)
            self.assertAlmostEqual(frame.origin[2], site.table)
            np.testing.assert_allclose(estimate.centers[:, 2], g.height / 2)
            np.testing.assert_allclose(np.array(report['centers_base_m'])[:, 2], site.table + g.height / 2)

    def test_insertion_needs_a_table_and_a_raised_object(self):
        from realman_rl_simtoreal.insertion import locate_sides

        image, _ = oblique_sides(0, .55, 15)
        on_block = image.rgb.any(axis=2)
        for depth, reason in ((np.full_like(image.depth_m, .55), '相对顶面高度不符'),
                              (np.where(on_block, image.depth_m, 0), '局部桌面缺测'),
                              (np.where(on_block, 0, image.depth_m), '有效深度不足')):
            details = []
            sides = locate_sides(replace(image, depth_m=depth), .044, .0012, height=.041,
                                 local_table=True, diagnostics=details)
            self.assertEqual(sides, [None, None])
            self.assertEqual([row['reason'] for _, row in details], [reason, reason])

    def test_oblique_insertion_rejects_side_wall_bias(self):
        from realman_rl_simtoreal.insertion import locate_sides

        for tilt, distance, yaw in ((15, .77, 0), (23, .60, 35), (30, .45, 90), (-20, .65, -25)):
            with self.subTest(tilt=tilt, distance=distance, yaw=yaw):
                image, centers = oblique_sides(tilt, distance, yaw)
                details = []
                sides = locate_sides(image, .044, .0012, height=.041, diagnostics=details)
                self.assertTrue(all(s is not None for s in sides))
                for (point, angle, _), center, (_, stats) in zip(sides, centers, details):
                    self.assertGreater(max(stats['color']['size_mm']), 48.4)
                    self.assertEqual(stats['fit'], 'top')
                    np.testing.assert_allclose(point, center, atol=.001)
                    self.assertLess(abs((np.rad2deg(angle) - yaw + 45) % 90 - 45), 1.)

    def test_insertion_archive_and_rejection_details(self):
        import cv2
        from realman_rl_simtoreal.deployment import RunLog
        from realman_rl_simtoreal.hardware.safety import MotionSafetyError
        from realman_rl_simtoreal.preflight import InsertionSite, observe_insertion

        image, _ = oblique_sides(20, .55, 15)
        site = InsertionSite()
        state = SimpleNamespace(joint_deg=np.zeros(6))
        snapshot = SimpleNamespace(state=state)
        for failed in (False, True):
            rgb, depth = image.rgb.copy(), image.depth_m.copy()
            if failed:
                rgb[rgb[..., 0] > 0] = 0
                depth[rgb[..., 2] > 0] = 0
            batch = [(replace(image, rgb=rgb, depth_m=depth, timestamp=float(i)), state) for i in range(12)]
            with self.subTest(failed=failed), TemporaryDirectory() as root, \
                 patch('realman_rl_simtoreal.preflight.require_policy_camera'), \
                 patch('realman_rl_simtoreal.preflight.RealCubeLocalizer.wrist_frame', side_effect=batch):
                log = RunLog(root)
                log.stage('observation')
                if failed:
                    with self.assertRaisesRegex(MotionSafetyError, '黄色 12 帧HSV 连通域不足.*深蓝 12 帧有效深度不足'):
                        observe_insertion(site, None, None, snapshot, log=log)
                else:
                    *_, report = observe_insertion(site, None, None, snapshot, log=log)
                    self.assertEqual(report['valid_frames'], 12)
                    self.assertAlmostEqual(report['gap_m'], .025, delta=.001)
                log.finish('failed' if failed else 'read_only')
                rows = (log.directory / 'trace.jsonl').read_text().splitlines()
                self.assertEqual(len(rows), 12)
                self.assertEqual(json.loads(rows[-1])['frame'], 11)
                self.assertEqual('reason' in json.loads(rows[0])['yellow'], failed)
                with np.load(log.directory / 'observation.npz') as data:
                    np.testing.assert_array_equal(data['timestamp'], np.arange(12))
                    np.testing.assert_array_equal(data['rgb'][0], rgb)
                    np.testing.assert_array_equal(data['depth_m'][-1], depth)
                    np.testing.assert_array_equal(data['camera_to_base'][0], image.camera_to_base)
                    for i, bounds in enumerate(site.vision['side_hsv']):
                        np.testing.assert_array_equal(data['hsv_masks'][0, i], orange_mask(rgb, *bounds))
                np.testing.assert_array_equal(cv2.imread(str(log.directory / 'observation.png')), rgb[..., ::-1])
                self.assertTrue((log.directory / 'hsv.png').is_file())

    def test_insertion_lateral_offset_follows_yellow_to_blue_once(self):
        from realman_rl_simtoreal.control import rotation_matrix
        from realman_rl_simtoreal.preflight import InsertionSite, fuse_sides

        site = InsertionSite()
        self.assertEqual(site.vision['lateral_offset_m'], .0015)
        for yaw in np.deg2rad([0., 90., -135.]):
            axes = rotation_matrix([0., 0., yaw])
            origin = np.array([.32, -.15, site.table])
            # 两块沿槽口稍有错位，补偿方向仍应取 Task X。
            pair = [(origin + axes @ [sign * .034, sign * .002, .0205], yaw, 1.) for sign in (-1, 1)]
            site.vision['lateral_offset_m'] = 0
            raw, before, entry, original = fuse_sides(site, [pair] * 12)
            np.testing.assert_allclose(raw.origin, origin, atol=1e-12)
            for offset in (.0015, -.001):
                site.vision['lateral_offset_m'] = offset
                frame, estimate, start, report = fuse_sides(site, [pair] * 12)
                shift = axes[:, 0] * offset
                np.testing.assert_allclose(frame.origin, origin + shift, atol=1e-12)
                np.testing.assert_allclose(frame.axes, raw.axes, atol=1e-12)
                for field in ('centers_base_m', 'start_tcp_base_m', 'corners_base_m'):
                    np.testing.assert_allclose(report[field], np.array(original[field]) + shift, atol=1e-12)
                np.testing.assert_allclose(estimate.centers @ frame.axes.T + frame.origin, report['centers_base_m'])
                np.testing.assert_array_equal(estimate.centers, before.centers)
                np.testing.assert_array_equal(start, entry)
                self.assertEqual(report['gap_m'], original['gap_m'])
                self.assertEqual(report['margin_m'], original['margin_m'])

    def test_insertion_pair_and_fixed_virtual_frame(self):
        from realman_rl_simtoreal.control import rotation_matrix, transform
        from realman_rl_simtoreal.hardware.safety import MotionSafetyError
        from realman_rl_simtoreal.insertion import DOWN, boundary_margin, locate_sides
        from realman_rl_simtoreal.preflight import InsertionSite, fuse_sides

        site = InsertionSite()
        site.vision['lateral_offset_m'] = 0  # 验证关闭补偿时原有的绝对位置
        rgb = np.zeros((480, 640, 3), np.uint8)
        rgb[196:285, 207:296] = [162, 145, 45]
        rgb[196:285, 345:434] = [0, 74, 151]
        rgb[364:430, 320:405] = [18, 72, 58]  # 夹持的绿色块
        intrinsics = np.array([[600., 0., 320.], [0., 600., 240.], [0., 0., 1.]])
        for angle in (0., 45., -45., 90., 179., -135.):
            axes = rotation_matrix([0., 0., np.deg2rad(angle)])
            origin = np.array([.34 + angle * .0001, -.23, site.table])
            pose = transform(origin + [0., 0., .341], axes @ DOWN)
            image = RgbdFrame(rgb, np.full((480, 640), .3), intrinsics, pose, 1.)
            pair = locate_sides(image, .044, site.table + .041, site.vision['side_hsv'], height=.041)
            self.assertTrue(all(x is not None for x in pair))
            bad = [(p + .02, yaw, score) for p, yaw, score in pair]
            frame, estimate, start, vision = fuse_sides(site, [pair] * 8 + [bad])
            self.assertEqual(vision['valid_frames'], 8)
            np.testing.assert_allclose(frame.origin, origin, atol=1e-6)
            np.testing.assert_allclose(frame.axes, axes, atol=1e-6)
            self.assertAlmostEqual(vision['gap_m'], .025, places=6)
            p, tool = frame.to_base(start, np.array(DOWN))
            np.testing.assert_allclose(p + tool @ site.geometry.tip_tcp, origin + [0., 0., .051], atol=1e-6)
            np.testing.assert_allclose(estimate.centers[:, 2], .0205, atol=1e-6)
            self.assertAlmostEqual(vision['clearance_min_size_only_m'], .0035, places=6)
            local, rot = frame.to_task(p, tool)
            np.testing.assert_allclose(local, start, atol=1e-12)
            np.testing.assert_allclose(rot, DOWN, atol=1e-12)
            corners = np.array(vision['corners_base_m'])
            np.testing.assert_allclose((corners - origin) @ axes,
                                       [[-.065,-.03,0], [.065,-.03,0], [.065,.03,0], [-.065,.03,0]], atol=1e-6)
            estimate.centers[1, 0] += .009
            self.assertLess(boundary_margin(estimate.centers, estimate.rotations, site.geometry), 0)
            np.testing.assert_allclose(frame.origin, origin, atol=1e-6)
        with self.assertRaises(MotionSafetyError):
            fuse_sides(site, [pair] * 7)
        wide = [(np.array([x, 0., .02]), 0., 1.) for x in (-.044, .044)]
        self.assertLess(fuse_sides(site, [wide] * 8)[-1]['margin_m'], 0.)
        image.depth_m[:] = .341  # 颜色仍在，深度落在桌面上，不能据此放行。
        details = []
        self.assertEqual(locate_sides(image, .044, .001, site.vision['side_hsv'], height=.041,
                                      diagnostics=details), [None, None])
        self.assertTrue(all('顶面高度' in stats['reason'] for _, stats in details))

    def test_hsv_mask_has_white_orange_target_and_black_background(self):
        rgb = np.array([[[230, 89, 25], [122, 82, 46], [255, 255, 255], [25, 89, 230]]], dtype=np.uint8)
        mask = orange_mask(rgb)
        np.testing.assert_array_equal(mask, [[255, 0, 0, 0]])
        self.assertEqual(mask.dtype, np.uint8)
        for low, high in [((-1, 0, 0), (25, 255, 255)), ((0, 0, 0), (180, 255, 255)), ((30, 1, 1), (10, 255, 255))]:
            with self.assertRaises(ValueError):
                orange_mask(rgb, low, high)

    def test_backprojection_respects_cv_axes_and_base_extrinsics(self):
        pose = np.eye(4)
        pose[:3, :3] = np.diag([1.0, -1.0, -1.0])
        pose[:3, 3] = [0.1, 0.2, 0.5]
        frame = RgbdFrame(
            np.zeros((5, 5, 3), dtype=np.uint8),
            np.full((5, 5), 2.0),
            np.array([[100.0, 0, 2], [0, 100.0, 2], [0, 0, 1.0]]),
            pose,
            0.0,
        )
        np.testing.assert_allclose(
            backproject(frame, [[3, 2], [2, 3]]), [[0.12, 0.2, -1.5], [0.1, 0.18, -1.5]], atol=1e-12
        )
        with self.assertRaises(ValueError):
            backproject(frame, [[9, 0]])

    def test_invalid_calibration_is_rejected(self):
        frame = synthetic_cube()
        wrong = frame.camera_to_base.copy()
        wrong[0, 0] = 2
        with self.assertRaises(ValueError):
            replace(frame, camera_to_base=wrong)
        wrong = frame.intrinsics.copy()
        wrong[0, 0] = 0
        with self.assertRaises(ValueError):
            replace(frame, intrinsics=wrong)

    def test_depth_cube_center_is_recovered_at_several_heights(self):
        detector = OrangeCubeDetector()
        for position in ((0.04, 0, 0.05), (0.035, -0.008, 0.08), (0.03, 0.005, 0.035)):
            found = detector.detect(synthetic_cube(position))
            self.assertIsNotNone(found)
            # At this low fixture resolution the visible edge can fall
            # between pixels; tolerance is below one projected pixel.
            np.testing.assert_allclose(found.position_m, position, atol=0.0008)
            self.assertGreater(found.confidence, 0.8)
            self.assertGreater(found.normal[2], 0.99)

    def test_visible_face_geometry_handles_partial_finger_occlusion(self):
        full = synthetic_cube()
        occluded = synthetic_cube(occlude=True)
        self.assertLess(np.count_nonzero(orange_mask(occluded.rgb)), np.count_nonzero(orange_mask(full.rgb)))
        found = OrangeCubeDetector().detect(occluded)
        self.assertIsNotNone(found)
        np.testing.assert_allclose(found.position_m, [0.04, 0, 0.05], atol=0.0008)

    def test_visible_faces_recover_center_at_grasp_tilt(self):
        center = (0.04, 0, 0.05)
        frame = synthetic_cube(center, tilt_rad=-np.arccos(0.94))
        found = OrangeCubeDetector(compensate_tilt=True).detect(frame)
        self.assertIsNotNone(found)
        self.assertGreater(found.normal[2], 0.90)
        self.assertLess(found.normal[2], 0.95)
        np.testing.assert_allclose(found.position_m, center, atol=0.001)

    def test_missing_colour_or_depth_does_not_fabricate_a_pose(self):
        detector = OrangeCubeDetector()
        frame = synthetic_cube()
        self.assertIsNone(detector.detect(replace(frame, rgb=np.zeros_like(frame.rgb))))
        self.assertIsNone(detector.detect(replace(frame, depth_m=np.zeros_like(frame.depth_m))))
        self.assertIsNone(detector.detect(replace(frame, depth_m=np.full_like(frame.depth_m, np.nan))))

    def test_velocity_and_staleness_come_only_from_camera_history(self):
        tracker = VisualTracker(OrangeCubeDetector(), timeout=0.25)
        tracker.update(synthetic_cube(timestamp=0.0))
        tracker.update(synthetic_cube(center=(0.041, 0, 0.05), timestamp=0.1))
        state = tracker.state(0.1)
        np.testing.assert_allclose(state['velocity_m_s'], [0.0025, 0, 0], atol=0.001)
        last = state['position_m'].copy()
        frame = synthetic_cube(timestamp=0.2)
        tracker.update(replace(frame, rgb=np.zeros_like(frame.rgb)))
        state = tracker.state(0.4)
        self.assertFalse(state['visible'])
        self.assertTrue(state['expired'])
        self.assertEqual(state['confidence'], 0)
        np.testing.assert_array_equal(state['position_m'], last)
        tracker.reset()
        with self.assertRaisesRegex(ValueError, 'not detected'):
            tracker.state(0.4)


class Distortion(Enum):
    none = 0
    brown_conrady = 1
    inverse_brown_conrady = 2
    modified_brown_conrady = 3


class Clock(Enum):
    hardware_clock = 0
    global_time = 1
    system_time = 2


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((2, 4, 3), dtype=np.uint8)
        self.rgb[:, 1] = [5, 219, 12]
        self.z16 = np.array([[100, 120, 0, 170], [200, 300, 400, 500]], dtype=np.uint16)
        self.intr = SimpleNamespace(
            width=4, height=2, fx=100.0, fy=80.0, ppx=1.0, ppy=0.5, coeffs=[0] * 5, model=Distortion.none
        )
        self.color_stream = Mock()
        self.color_stream.as_video_stream_profile.return_value = self.color_stream
        self.color_stream.get_intrinsics.return_value = self.intr
        self.color_stream.fps.return_value = 30
        self.depth_stream = Mock()
        self.depth_stream.as_video_stream_profile.return_value = self.depth_stream
        self.depth_stream.fps.return_value = 30
        self.extr = SimpleNamespace(rotation=np.eye(3).flatten(order="F"), translation=[0.0, 0.0, 0.0])
        self.color_stream.get_extrinsics_to.return_value = self.extr

        devices = [Mock()]
        devices[0].get_info.side_effect = {"serial": "A", "name": "Fake Camera"}.__getitem__
        self.context = Mock()
        self.context.query_devices.return_value = devices
        self.profile = Mock()
        self.profile.get_stream.side_effect = {"color": self.color_stream, "depth": self.depth_stream}.__getitem__
        self.profile.get_device.return_value.first_depth_sensor.return_value.get_depth_scale.return_value = 0.002
        self.pipeline = Mock()
        self.pipeline.start.return_value = self.profile
        self.cfg = Mock()
        self.align = Mock()
        self.align.process.return_value.get_depth_frame.return_value.get_data.return_value = self.z16
        self.rs = SimpleNamespace(
            context=Mock(return_value=self.context),
            config=Mock(return_value=self.cfg),
            pipeline=Mock(return_value=self.pipeline),
            align=Mock(return_value=self.align),
            stream=SimpleNamespace(color="color", depth="depth"),
            format=SimpleNamespace(rgb8="rgb8", z16="z16"),
            camera_info=SimpleNamespace(serial_number="serial", name="name"),
            distortion=Distortion,
            rs2_project_point_to_pixel=Mock(),
        )
        import_patch = patch("realman_rl_simtoreal.hardware.camera.import_module", return_value=self.rs)
        import_patch.start()
        self.addCleanup(import_patch.stop)
        self.frames = self.pair()
        self.pipeline.try_wait_for_frames.return_value = (True, self.frames)

    def pair(self, *, number=1, color_ms=111.0, depth_ms=110.0, clock=Clock.hardware_clock):
        frames = Mock()
        rgb, depth = frames.get_color_frame.return_value, frames.get_depth_frame.return_value
        rgb.get_data.return_value = self.rgb
        depth.get_units.return_value = 0.002
        for frame, timestamp, sequence in ((rgb, color_ms, number), (depth, depth_ms, number + 3)):
            frame.get_timestamp.return_value = timestamp
            frame.get_frame_timestamp_domain.return_value = clock
            frame.get_frame_number.return_value = sequence
        return frames

    def test_alignment_intrinsics_optical_z_and_timestamp(self):
        angle = 0.05
        c, s = np.cos(angle), np.sin(angle)
        self.extr.rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).flatten(order="F")
        self.extr.translation = [0, 0, 0.02]
        with RealSenseCamera(serial="A", width=4, height=2) as camera:
            sample = camera.capture(fresh=True)
            np.testing.assert_array_equal(sample.rgb, self.rgb)
            self.assertIsNot(sample.rgb, self.rgb)
            factor = c - s * (np.arange(4) - 1) / 100
            expected_z = np.where(self.z16 > 0, (self.z16 * 0.002 - 0.02) / factor, 0.0)
            np.testing.assert_allclose(sample.depth_m, expected_z, atol=1e-7)
            np.testing.assert_array_equal(camera.intrinsics, [[100, 0, 1], [0, 80, 0.5], [0, 0, 1]])
            self.assertEqual(camera.info["serial"], "A")
            self.assertEqual(sample.timing.color_clock, "hardware_clock")
            self.assertIsNone(sample.timing.host_capture_interval_s)
            self.assertEqual(sample.timing.depth_frame_number, 4)
            self.assertEqual(sample.timing.depth_timestamp_ms, 110.0)
            frame = sample.to_frame(np.eye(4))
            self.assertEqual(frame.timestamp, sample.timing.host_received_s)
        self.cfg.enable_device.assert_called_once_with("A")
        self.rs.align.assert_called_once_with("color")
        self.align.process.assert_called_once_with(self.frames)
        self.pipeline.poll_for_frames.assert_called_once()
        self.pipeline.stop.assert_called_once()

    def test_nonlinear_color_map_rectifies_both_streams(self):
        self.intr.model = Distortion.inverse_brown_conrady
        self.intr.coeffs[0] = 0.1
        # 测试 remap 的方向和配对，SDK 映射替身将原图索引向右移一列。
        self.rs.rs2_project_point_to_pixel.side_effect = lambda intr, ray: (
            ray[0] * intr.fx + intr.ppx + 1,
            ray[1] * intr.fy + intr.ppy,
        )
        with RealSenseCamera() as camera:
            sample = camera.capture()
        np.testing.assert_array_equal(sample.rgb[:, 0], self.rgb[:, 1])
        np.testing.assert_allclose(sample.depth_m[:, 0], self.z16[:, 1] * 0.002)
        np.testing.assert_array_equal(sample.depth_m[:, -1], [0, 0])
        self.assertEqual(self.rs.rs2_project_point_to_pixel.call_count, 8)

    def test_depth_width_keeps_color_calibration(self):
        with RealSenseCamera(width=4, height=2, depth_width=6) as camera:
            sample = camera.capture()
            self.assertEqual(sample.depth_m.shape, (2, 4))
            self.assertEqual(sample.rgb.shape, (2, 4, 3))
            self.cfg.enable_stream.assert_any_call('color', 4, 2, 'rgb8', 30)
            self.cfg.enable_stream.assert_any_call('depth', 6, 2, 'z16', 30)

    def test_global_clock_interval_and_duplicate_frame_is_dropped(self):
        first = self.pair(color_ms=10_005, depth_ms=10_001, clock=Clock.global_time)
        newer = self.pair(number=2, color_ms=10_023, depth_ms=10_019, clock=Clock.global_time)
        self.pipeline.try_wait_for_frames.side_effect = [(True, first), (True, first), (True, newer)]
        with patch("realman_rl_simtoreal.hardware.camera.time", return_value=10.03):
            with RealSenseCamera() as camera:
                a = camera.capture().timing
                b = camera.capture().timing
        np.testing.assert_allclose(a.host_capture_interval_s, np.array([-0.029, -0.025]) + a.host_received_s)
        self.assertEqual(b.color_frame_number, 2)
        self.assertEqual(self.pipeline.try_wait_for_frames.call_count, 3)

    def test_bad_pair_skew_and_timeout_close_stream(self):
        bad = self.pair(color_ms=10_000, depth_ms=10_200, clock=Clock.global_time)
        self.pipeline.try_wait_for_frames.side_effect = [(True, bad), (False, None), (False, None)]
        with self.assertRaisesRegex(HardwareTimeout, "时间差"), RealSenseCamera() as camera:
            camera.capture()
        with self.assertRaises(HardwareTimeout), RealSenseCamera(timeout_ms=22) as camera:
            camera.capture()
        self.assertEqual(self.pipeline.stop.call_count, 2)

    def test_startup_pair_with_old_depth_is_skipped_until_recovery(self):
        bad = self.pair(color_ms=9400, depth_ms=9000, clock=Clock.global_time)
        good = self.pair(number=2, color_ms=10_000, depth_ms=10_003, clock=Clock.global_time)
        self.pipeline.try_wait_for_frames.side_effect = [(True, bad), (True, good)]
        with RealSenseCamera() as camera:
            sample = camera.capture()
        self.assertEqual(sample.timing.color_frame_number, 2)
        self.align.process.assert_called_once_with(good)
