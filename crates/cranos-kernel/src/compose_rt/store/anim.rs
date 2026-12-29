use cranos_runtime::compose_shell_files_hotpath::ComposeEasingKind;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::compose_eval_easing;

pub(in crate::compose_rt) type EasingKind = ComposeEasingKind;

fn eval_easing(kind: EasingKind, t: f32) -> f32 {
    compose_eval_easing(kind, t)
}

#[derive(Clone, Copy)]
pub(in crate::compose_rt) enum AnimSpec {
    Spring { damping_ratio: f32, stiffness: f32 },
    Tween { duration_s: f32, easing: EasingKind },
}

impl Default for AnimSpec {
    fn default() -> Self {
        Self::Spring {
            damping_ratio: 0.75,
            stiffness: 400.0,
        }
    }
}

pub(in crate::compose_rt) struct AnimTrack {
    pub(in crate::compose_rt) value: f32,
    pub(in crate::compose_rt) velocity: f32,
    pub(in crate::compose_rt) start: f32,
    pub(in crate::compose_rt) target: f32,
    pub(in crate::compose_rt) elapsed_s: f32,
    pub(in crate::compose_rt) spec: AnimSpec,
    pub(in crate::compose_rt) running: bool,
}

impl AnimTrack {
    pub(in crate::compose_rt) fn new(initial: f32) -> Self {
        Self {
            value: initial,
            velocity: 0.0,
            start: initial,
            target: initial,
            elapsed_s: 0.0,
            spec: AnimSpec::default(),
            running: false,
        }
    }

    pub(in crate::compose_rt) fn snap_to(&mut self, v: f32) {
        self.value = v;
        self.velocity = 0.0;
        self.start = v;
        self.target = v;
        self.elapsed_s = 0.0;
        self.running = false;
    }

    pub(in crate::compose_rt) fn animate_to(&mut self, target: f32, spec: AnimSpec) {
        if (self.target - target).abs() < 1e-4 && (self.value - target).abs() < 1e-4 {
            self.running = false;
            return;
        }
        if (self.target - target).abs() >= 1e-4 || !self.running {
            self.start = self.value;
            self.target = target;
            self.elapsed_s = 0.0;
            self.spec = spec;
            self.running = true;
        }
    }

    pub(in crate::compose_rt) fn step(&mut self, dt_s: f32) -> bool {
        if !self.running {
            return false;
        }
        match self.spec {
            AnimSpec::Tween { duration_s, easing } => {
                if duration_s <= 1e-4 {
                    self.snap_to(self.target);
                    return false;
                }
                self.elapsed_s += dt_s;
                let t = (self.elapsed_s / duration_s).clamp(0.0, 1.0);
                self.value = self.start + (self.target - self.start) * eval_easing(easing, t);
                if t >= 1.0 {
                    self.snap_to(self.target);
                }
            }
            AnimSpec::Spring {
                damping_ratio,
                stiffness,
            } => {
                let k = stiffness.clamp(1.0, 10_000.0);
                let zeta = damping_ratio.clamp(0.05, 4.0);
                let c = 2.0 * zeta * libm::sqrtf(k);
                let substeps = ((dt_s / 0.004).ceil() as usize).clamp(1, 16);
                let h = dt_s / (substeps as f32);
                for _ in 0..substeps {
                    let disp = self.value - self.target;
                    let accel = -k * disp - c * self.velocity;
                    self.velocity += accel * h;
                    self.value += self.velocity * h;
                }
                if (self.value - self.target).abs() < 0.001 && self.velocity.abs() < 0.01 {
                    self.snap_to(self.target);
                }
            }
        }
        self.running
    }
}
