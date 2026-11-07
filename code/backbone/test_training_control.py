import unittest
from transformers import TrainerControl, TrainerState
from training_control import StopAfterSteps


class StopTests(unittest.TestCase):
    def test_loss_threshold_save_and_stop(self):
        callback = StopAfterSteps(1500, 0.1)
        state = TrainerState(global_step=120, max_steps=9375)
        for loss, expected in ((0.1001, False), (0.1, True), (0.09, True),
                               (float("nan"), False), (float("inf"), False)):
            control = TrainerControl()
            callback.on_log(None, state, control, logs={"loss": loss})
            self.assertEqual(control.should_training_stop, expected)
            self.assertEqual(control.should_save, expected)
        self.assertEqual(state.max_steps, 9375)

    def test_nontraining_metrics_do_not_stop(self):
        callback = StopAfterSteps(1500, 0.1)
        for logs in (None, {}, {"eval_loss": 0.01}, {"train_loss": 0.01}):
            control = TrainerControl()
            callback.on_log(None, TrainerState(), control, logs=logs)
            self.assertFalse(control.should_training_stop)
        control = TrainerControl()
        StopAfterSteps(1500).on_log(None, TrainerState(), control, logs={"loss": 0.01})
        self.assertFalse(control.should_training_stop)

    def test_invalid_threshold(self):
        for value in (True, 0, -1, "0.1", float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                StopAfterSteps(1500, value)

    def test_save_stop_without_changing_schedule(self):
        callback = StopAfterSteps(1500)
        state = TrainerState(global_step=1499, max_steps=9375)
        control = TrainerControl()
        callback.on_train_begin(None, state, control)
        callback.on_step_end(None, state, control)
        self.assertFalse(control.should_training_stop)
        state.global_step = 1500
        callback.on_step_end(None, state, control)
        self.assertTrue(control.should_training_stop)
        self.assertTrue(control.should_save)
        self.assertEqual(state.max_steps, 9375)

    def test_resume_to_later_step(self):
        state = TrainerState(global_step=1500, max_steps=9375)
        with self.assertRaises(ValueError):
            StopAfterSteps(1500).on_train_begin(None, state, TrainerControl())
        StopAfterSteps(2000).on_train_begin(None, state, TrainerControl())

    def test_reject_invalid_budget(self):
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                StopAfterSteps(value)
        with self.assertRaises(ValueError):
            StopAfterSteps(10000).on_train_begin(
                None, TrainerState(max_steps=9375), TrainerControl())


if __name__ == "__main__":
    unittest.main()
