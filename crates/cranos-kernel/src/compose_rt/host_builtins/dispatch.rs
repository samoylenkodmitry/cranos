use alloc::string::String;

use cranos_runtime::cranscript::Val;
use cranos_runtime::tasks::Sensor;

use super::super::host_core::ComposeHost;

impl ComposeHost<'_> {
    pub(in crate::compose_rt) fn eval_effect(
        &mut self,
        name: &str,
        args: &mut [Val],
    ) -> Option<Result<Val, String>> {
        let res = match name {
            // Runtime primitives, state, sensors, actions & timers
            "Modifier" => self.builtin_modifier(),
            "TextStyle" => self.builtin_text_style(args),
            "frame_time_secs" => Ok(Val::Float(self.frame_time_s() as f64)),
            "now_ms" => Ok(Val::Int(self.now_ms_host())),
            "now_us" => Ok(Val::Int(self.now_ms_host().saturating_mul(1000))),
            "state_get" => self.builtin_state_get(args),
            "state_set" => self.builtin_state_set(args),
            "task_value" => self.builtin_task_value(args),
            "sensor_value" => self.builtin_sensor_value(args),
            "temp_cpu" => self.read_sensor_host(Sensor::Cpu),
            "temp_gpu" => self.read_sensor_host(Sensor::Gpu),
            "fan_cpu" => self.read_sensor_host(Sensor::CpuFan),
            "fan_gpu" => self.read_sensor_host(Sensor::GpuFan),
            "cpu_mhz" => self.read_sensor_host(Sensor::Clock),
            "invoke_action" => self.builtin_invoke_action(args),
            "query_set" => self.builtin_query_set(args),
            "timer_after" => self.builtin_timer_after(args),
            "timer_every" => self.builtin_timer_every(args),

            // Reactive state, effects & animations
            "spring" => self.builtin_spring(args),
            "tween" => self.builtin_tween(args),
            "mutable_state" => self.builtin_mutable_state(args),
            "animatable" => self.builtin_animatable(args),
            "remember" => self.builtin_remember(args),
            "derived_state" => self.builtin_derived_state(args),
            "launched_effect" => self.builtin_launched_effect(args),
            "remember_scroll_state" => self.builtin_remember_scroll_state(args),
            "remember_text_state" => self.builtin_remember_text_state(args),
            "animate_float" => self.builtin_animate_float(args),
            "animate_color" => self.builtin_animate_color(args),

            // Layout containers & scoping
            "key" => self.builtin_key(args),
            "Column" => self.builtin_column(args),
            "Row" => self.builtin_row(args),
            "Box" => self.builtin_box(args),
            "Card" | "Surface" => self.builtin_card_or_surface(name, args),
            "Spacer" => self.builtin_spacer(args),
            "Divider" => self.builtin_divider(args),
            "LazyColumn" => self.builtin_lazy_column(args),

            // Basic controls
            "Text" => self.builtin_text(args),
            "Button" => self.builtin_button(args),
            "TextField" => self.builtin_text_field(args),
            "ProgressBar" => self.builtin_progress_bar(args),

            // Toggles & sliders
            "Slider" => self.builtin_slider(args),
            "Switch" => self.builtin_switch(args),
            "Checkbox" => self.builtin_checkbox(args),

            // Custom drawing & session shaders
            "Canvas" => self.builtin_canvas(args),
            "ShaderRect" => self.builtin_shader_rect(args),

            _ => return None,
        };
        Some(res)
    }
}
