import importlib.util
import sys
import threading
import unittest
from unittest.mock import Mock, patch

if importlib.util.find_spec("mujoco"):
    from h1_gestures import proact_h1 as h1
else:
    h1 = None


@unittest.skipUnless(h1 and h1.SCENE.exists() and h1.G1.exists(), "Нужны модели ProAct и MuJoCo")
class H1MotionTests(unittest.TestCase):
    def setUp(self):
        self.arms = h1.H1Arms()
        self.rest = h1.pd.DataFrame(0., index=range(16), columns=self.arms.source_joints)

    def test_degrees_from_live_match_radians_from_csv(self):
        raw = h1.pd.DataFrame({
            f"{side}_{part}_{axis}rotation": h1.np.linspace(0, 40, 16)
            for side in h1.SIDES for part, axis in h1.G1_AXES.items()
        })
        expected = self.rest.copy()
        expected.loc[:, :] = h1.np.radians(h1.np.linspace(0, 40, 16))[:, None]
        h1.np.testing.assert_allclose(h1.bvh_joint_radians(raw), expected)

    def test_wrist_only_wave_moves_corresponding_arm(self):
        self.rest["right_wrist_yaw_joint"] = h1.np.linspace(0, 0.9, 16)
        poses = self.arms.convert(self.rest)
        h1.np.testing.assert_allclose(poses[:, :4], 0, atol=1e-5)
        h1.np.testing.assert_allclose(poses[0], self.arms.home, atol=1e-5)
        self.assertGreater(h1.np.max(abs(poses[-1, 4:])), 0.1)
        for side, arm in enumerate(self.arms.arms):
            part = poses[:, 4*side:4*side+4]
            self.assertTrue(((arm.limits[0] <= part) & (part <= arm.limits[1])).all())
        first = self.arms.convert(self.rest.iloc[:8])
        second = self.arms.convert(self.rest.iloc[8:], first[-1])
        h1.np.testing.assert_allclose(h1.np.concatenate([first, second]), poses, atol=1e-6)

    def test_text_gesture_keeps_late_peak_and_audio_only_drops_padding(self):
        cue = h1.pd.DataFrame({"right_elbow_joint": [0., 0., 0., 1., 0.]})
        gesture = h1.frames_for_speech(cue, 4, True)
        self.assertGreater(gesture.iloc[:, 0].max(), 0.6)
        self.assertEqual(gesture.iloc[-1, 0], 0.)
        audio = h1.frames_for_speech(cue, 3, False)
        h1.np.testing.assert_array_equal(audio.iloc[:, 0], [0., 0., 0.])


@unittest.skipUnless(h1, "Нужен Python симулятора")
class GestureTransitions(unittest.TestCase):
    def setUp(self):
        self.playback = h1.GesturePlayback(h1.np.zeros(8))
        self.frames = h1.np.ones((30, 8))

    def test_append_extends_pending_and_active_only_with_matching_token(self):
        with patch.dict(sys.modules, {"proact_h1": h1, "realtime_client": Mock()}):
            from h1_gestures.proact_live import ConversationMotion, audio_windows
        state = ConversationMotion(Mock(home=h1.np.zeros(8)))
        received = []

        def generate(source, rate, cue, cancelled):
            for block, last in audio_windows(source, rate):
                received.append((block, last))
                yield self.frames

        state.generate = generate
        rate = 16000
        head = b"\x01\x00" * (rate * 2)
        middle = b"\x02\x00" * (rate * 2)
        end = b"\x03\x00" * rate
        token = state.prepare(bytes(rate // 2) + head, rate, "explain", more=True)
        self.assertFalse(state.append("wrong", middle, rate, False))
        self.assertFalse(state.append(token, middle, rate * 2, False))
        self.assertFalse(state.append(token, end, rate, False))
        self.assertTrue(state.append(token, middle, rate, False))
        self.assertIsNone(state.playback.frames)
        origin = h1.time.monotonic()
        self.assertTrue(state.command("sync", token, origin))
        self.assertTrue(state.append(token, end, rate, True))
        self.assertFalse(state.append(token, end, rate, True))
        self.assertTrue(state.generate_lock.acquire(timeout=1))
        state.generate_lock.release()
        self.assertEqual(received, [(head, False), (middle, False), (end, True)])
        self.assertAlmostEqual(state.playback.started, origin + .25)
        self.assertAlmostEqual(state.playback.speech_end, origin + 5.25)
        self.assertTrue(state.command("finish", token))
        self.assertFalse(state.append(token, end, rate, True))
        token = state.prepare(head, rate, "explain", more=True)
        self.assertTrue(state.command("cancel", token))
        self.assertTrue(state.generate_lock.acquire(timeout=1))
        state.generate_lock.release()
        self.assertFalse(state.append(token, end, rate, True))

    def test_prepare_starts_with_first_window_and_appends_without_restarting(self):
        with patch.dict(sys.modules, {"proact_h1": h1, "realtime_client": Mock()}):
            from h1_gestures.proact_live import ConversationMotion
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                state = ConversationMotion(Mock(home=h1.np.zeros(8)))
                release = threading.Event()
                def chunks(pcm, rate, cue, cancelled):
                    yield self.frames
                    if not release.wait(2):
                        raise TimeoutError("клиент не начал воспроизведение")
                    yield -self.frames
                state.generate = chunks
                token = state.prepare(b"\x01\x00" * 64000, 16000, "wave")
                self.assertFalse(release.is_set())
                self.assertTrue(state.command("sync", token, origin=h1.time.monotonic()))
                started = state.playback.started
                if cancel:
                    self.assertTrue(state.command("cancel", token))
                release.set()
                self.assertTrue(state.generate_lock.acquire(timeout=2))
                state.generate_lock.release()
                self.assertEqual(len(state.playback.frames), 30 if cancel else 60)
                self.assertEqual(state.playback.started, started)
                self.assertEqual(state.command("finish", token), not cancel)

    def test_normal_stop_finishes_tail_then_returns_to_rest(self):
        self.playback.play(self.frames, 0.8, 0.)
        before = self.playback.sample(0.8)
        self.playback.stop(0.8)
        h1.np.testing.assert_allclose(self.playback.sample(0.8), before)
        self.assertGreater(self.playback.sample(1.)[0], 0.99)
        halfway = self.playback.sample(1.45)[0]
        self.assertTrue(0.1 < halfway < 0.9)
        h1.np.testing.assert_array_equal(self.playback.sample(3.), self.playback.home)

    def test_interrupt_and_next_phrase_continue_from_pose_in_motion(self):
        self.playback.play(self.frames, 1., 0.)
        before = self.playback.sample(0.17)
        self.playback.stop(0.17)
        h1.np.testing.assert_allclose(self.playback.sample(0.17), before)
        previous = self.playback.sample(0.25)
        self.playback.play(-self.frames, 1., 0.25)
        h1.np.testing.assert_allclose(self.playback.sample(0.25), previous)
        samples = h1.np.stack([self.playback.sample(t) for t in h1.np.arange(0.25, 1.24, 1/120)])
        self.assertLess(h1.np.abs(h1.np.diff(samples, axis=0)).max(), 5/120 + 1e-8)
        self.assertLess(samples[-1, 0], -0.99)

    def test_only_final_semantic_window_can_extend_past_speech(self):
        cue = h1.pd.DataFrame({"right_elbow_joint": h1.np.arange(120.)})
        for last, text, count in [(False, True, 60), (True, False, 60), (True, True, 72)]:
            track = h1.frames_for_speech(cue, 60, text, last_chunk=last)
            self.assertEqual(len(track), count)
            self.assertEqual(track.iloc[-1, 0], 119 if text else 59)

    def test_accent_follows_audio_clock_with_delayed_first_message(self):
        np = h1.np
        # Заданный речевой акцент через одну секунду от начала звука.
        frames = 0.32 * np.exp(-((np.arange(75) / h1.FPS - 1.) / 0.18)**2)
        clock = 22.
        p = h1.GesturePlayback(np.zeros(1))
        p.play(frames[:, None], 2.5, clock + 0.032, origin=clock)
        times = np.arange(0.032, 2.532, 1/120)
        poses = []
        for i, t in enumerate(times):
            if i % 12 == 0:
                # Миллисекундный шум измерения времени аудиодрайвером.
                p.sync(clock + 0.001 * (-1)**(i//12), clock + t)
            poses.append(p.sample(clock + t)[0])
        self.assertLess(abs(times[np.argmax(poses)] - 1.), 1/60)
        self.assertGreater(max(poses), 0.28)

    def test_device_preroll_does_not_start_the_gesture(self):
        self.playback.play(self.frames, 1., 10., origin=10.25)
        h1.np.testing.assert_array_equal(self.playback.sample(10.24), self.playback.home)
        self.assertGreater(self.playback.sample(10.5)[0], 0.5)

    def test_padding_does_not_shift_accent_in_short_text_conditioned_phrase(self):
        cue = h1.pd.DataFrame({"right_elbow_joint": h1.np.zeros(60)})
        cue.iloc[8, 0] = 1.
        track = h1.frames_for_speech(cue, 12, True, last_chunk=True, window_frames=60)
        self.assertEqual(len(track), 24)
        self.assertEqual(track.iloc[:, 0].idxmax(), 8)


@unittest.skipUnless(h1, "Нужен Python с MuJoCo")
class PhysicalArmOutput(unittest.TestCase):
    def test_idle_order_and_invalid_frame(self):
        from h1_gestures.proact_robot import robot_frame
        state = Mock()
        state.arms.home = h1.np.arange(8) * 0.1
        state.robot_pose.return_value = None
        self.assertEqual(robot_frame(state), b"IDLE\n")
        state.robot_pose.return_value = state.arms.home + h1.np.arange(8) / 10
        fields = robot_frame(state).split()
        self.assertEqual(fields[0], b"ARMS")
        h1.np.testing.assert_allclose([float(x) for x in fields[1:]], [.4,.5,.6,.7,0,.1,.2,.3])
        state.robot_pose.return_value[0] = h1.np.nan
        with self.assertRaises(ValueError):
            robot_frame(state)

    def test_playback_requires_audio_and_expires_on_lost_clock(self):
        with patch.dict(sys.modules, {"proact_h1": h1, "realtime_client": Mock()}):
            from h1_gestures.proact_live import ConversationMotion
        from h1_gestures.proact_robot import robot_frame
        state = ConversationMotion(Mock(home=h1.np.zeros(8)))
        def chunks(*_):
            yield h1.np.full((60, 8), 0.1)

        state.generate = chunks
        with patch.object(h1.time, "monotonic", return_value=10.) as clock:
            token = state.prepare(b"\x01\x00" * 32000, 16000, "explain")
            self.assertEqual(robot_frame(state), b"IDLE\n")
            self.assertTrue(state.command("sync", token, origin=10.))
            clock.return_value = 10.1
            self.assertTrue(robot_frame(state).startswith(b"ARMS "))
            clock.return_value = 10.9
            robot_frame(state)
            self.assertFalse(state.command("sync", token, origin=10.))
            clock.return_value = 15.
            self.assertEqual(robot_frame(state), b"IDLE\n")
