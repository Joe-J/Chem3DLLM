"""Early inspection checkpoints without changing the optimizer LR horizon."""
import math
from transformers import TrainerCallback


class StopAfterSteps(TrainerCallback):
    def __init__(self, step, loss_threshold=None):
        if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
            raise ValueError("stop_after_steps must be a positive integer")
        self.step = step
        if loss_threshold is not None and (
            isinstance(loss_threshold, bool) or not isinstance(loss_threshold, (int, float))
            or not math.isfinite(loss_threshold) or loss_threshold <= 0
        ):
            raise ValueError("stop_loss must be a finite positive number")
        self.loss_threshold = loss_threshold

    def on_log(self, args, state, control, logs=None, **kwargs):
        # Trainer logs the distributed mean training loss for the logging interval.
        # Do not interpret eval_loss or final train_loss as the requested criterion.
        if self.loss_threshold is not None and logs and "loss" in logs:
            value = float(logs["loss"])
            if math.isfinite(value) and value <= self.loss_threshold:
                control.should_save = True
                control.should_training_stop = True
        return control

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step >= self.step:
            raise ValueError("Resume checkpoint already reached stop_after_steps; set a later inspection step")
        if self.step > state.max_steps:
            raise ValueError("stop_after_steps exceeds the configured training horizon")
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.step:
            control.should_save = True
            control.should_training_stop = True
        return control
