pub(in crate::compose_rt) const STARTER_SHOWCASE: &str = r##"
fn App() {
    let count = remember(|| mutable_state(3));
    let level = remember(|| mutable_state(0.68));
    let active = remember(|| mutable_state(true));
    let show_grid = remember(|| mutable_state(true));
    let pulse = remember(|| animatable(1.0));
    let scroll = remember_scroll_state();

    launched_effect(count.get(), || {
        pulse.snap_to(1.09);
        pulse.animate_to(1.0, spring(0.55, 360.0));
    });

    let hero_accent = animate_color(
        if active.get() { Color.hex("#38bdf8") } else { Color.hex("#a78bfa") },
        tween(280, "fast_out_slow_in"),
    );
    let smooth_level = animate_float(level.get(), spring(0.75, 280.0));

    Column(
        Modifier.fill_max_size().vertical_scroll(scroll).padding(6),
        Arrangement.spaced_by(12),
        || {
            Box(
                Modifier
                    .fill_max_width()
                    .background_brush(Brush.linear([Color.hex("#0f172a"), Color.hex("#1e3a5f"), hero_accent.alpha(0.45)]), 14)
                    .rounded_corners(14)
                    .border(1.2, hero_accent.alpha(0.75), 14)
                    .padding(16),
                || {
                    Row(Modifier.fill_max_width(), Arrangement.space_between, Alignment.center_vertically, || {
                        Column(Arrangement.spaced_by(4), || {
                            Text("A Program in One Script", TextStyle(19, Color.white, 700));
                            Text("Change it with the AI model or in Code Studio", TextStyle(12.5, Color.white.alpha(0.8)));
                        });
                        Box(
                            Modifier
                                .graphics_layer(pulse.value(), pulse.value(), 0, 0, 0, 1, 6)
                                .background(hero_accent.alpha(0.22))
                                .rounded_corners(10)
                                .border(1, hero_accent, 10)
                                .padding_xy(14, 8),
                            || {
                                Text("Count " + count.get(), TextStyle(15, Color.white, 700));
                            },
                        );
                    });
                },
            );

            Row(Modifier.fill_max_width(), Arrangement.spaced_by(10), || {
                Card(Modifier.weight(1), Color.card, Color.line, 12, || {
                    Column(Arrangement.spaced_by(10), || {
                        Text("Buttons and Switches", TextStyle(14, Color.label, 700));
                        Row(Arrangement.spaced_by(8), || {
                            Button("-1", Color.hex("#334155"), || { count.set(count.get() - 1); });
                            Button("+1", Color.hex("#2563eb"), || { count.set(count.get() + 1); });
                            Button("Burst", Color.hex("#0d9488"), || {
                                pulse.snap_to(1.16);
                                pulse.animate_to(1.0, spring(0.42, 420.0));
                            });
                        });
                        Row(Arrangement.spaced_by(12), Alignment.center_vertically, || {
                            Switch(active.get(), |v| { active.set(v); }, hero_accent);
                            Text(if active.get() { "Cyan" } else { "Violet" }, TextStyle(12.5, Color.label));
                        });
                        Checkbox(show_grid.get(), |v| { show_grid.set(v); }, "Lines behind the bars", hero_accent);
                    });
                });

                Card(Modifier.weight(1), Color.card, Color.line, 12, || {
                    Column(Arrangement.spaced_by(10), || {
                        Text("Level: " + int(smooth_level * 100) + "%", TextStyle(14, Color.label, 700));
                        Slider(level.get(), |v| { level.set(v); }, 0.0, 1.0, 260.0, hero_accent);
                        ProgressBar(smooth_level, hero_accent, Color.control, 12);
                        Text("Click the slider to set the height of the bars.", TextStyle(11.5, Color.secondary));
                    });
                });
            });

            Card(Modifier.fill_max_width(), Color.card, Color.line, 12, || {
                Column(Arrangement.spaced_by(8), || {
                    Text("Drawing", TextStyle(14, Color.label, 700));
                    let lv = smooth_level;
                    let cnt = count.get();
                    let grid = show_grid.get();
                    Canvas(Modifier.fill_max_width().height(130), |c| {
                        let w = c.width();
                        let h = c.height();
                        c.round_rect(0, 0, w, h, 8, Color.control);
                        if grid {
                            for g in 1..4 {
                                let gy = h * g / 4.0;
                                c.line(8, gy, w - 8, gy, 1, Color.rgba(148, 163, 184, 0.16));
                            }
                        }
                        let bars = 18;
                        let step = (w - 24) / bars;
                        for i in 0..bars {
                            let phase = i * 0.45 + cnt * 0.6;
                            let amp = (0.25 + 0.72 * lv) * (0.5 + 0.5 * sin(phase));
                            let bh = (h - 24) * amp;
                            let bx = 12 + i * step + 2;
                            let bw = step - 5;
                            let col = Color.lerp(Color.hex("#38bdf8"), Color.hex("#a78bfa"), i / 17.0);
                            c.round_rect(bx, h - 12 - bh, bw, bh, 4, col);
                        }
                    });
                });
            });
        },
    );
}
"##;

pub(in crate::compose_rt) const API_DOCS: &str = r##"Use task_value("name","peak") or task_value("name","latest") to read a task (number or null).
Cranpose Live Compose Runtime (`compose_app` tool, files in `/ram/apps/<name>.cp.cs`):
Define `fn App() { ... }` using Jetpack-Compose-style declarative CranScript (supports `.` method chaining, `|| { ... }` / `|x| expr` closures, and `if cond { a } else { b }` expressions).

State & Lifecycle (keys are optional; positional Compose slot keys are assigned automatically):
- remember(|| init) / remember("key", || init)
- mutable_state(init) -> `.get()`, `.set(val)`, `.value`
- state_get("key", default?) / state_set("key", value)  // shared between generated actions and thin views
- timer_every(interval_ms, "handler", arg?)           // run-scoped periodic action timer
- derived_state(|| expr)
- launched_effect(dep, || { ... }) / launched_effect("key", dep, || { ... })
- remember_scroll_state() / remember_scroll_state("key") -> `.value()`, `.scroll_to(px)`
- remember_text_state(initial) / remember_text_state("key", initial) -> `.text()`, `.set(str)`
- key(id, || { ... }), frame_time_secs()

Animations (real damped springs & cubic-bezier tweens at ~60 Hz):
- spring(damping_ratio, stiffness)  // defaults: 0.75, 400.0
- tween(duration_ms, easing)        // easing: "linear", "ease", "ease_in", "ease_out", "ease_in_out", "fast_out_slow_in"
- animate_float(target, spec?) / animate_float("key", target, spec?)
- animate_color(color, spec?) / animate_color("key", color, spec?)
- animatable(initial) -> `.value()`, `.target()`, `.is_running()`, `.snap_to(v)`, `.animate_to(target, spec?)`

Modifier (`Modifier` or `Modifier()`, chainable):
- fill_max_size(), fill_max_size_fraction(f), fill_max_width(), fill_max_width_fraction(f), fill_max_height(), fill_max_height_fraction(f)
- size(s) / size(w, h), size_points(w, h), width(w), height(h), required_size(w, h), required_width(w), required_height(w), width_in(min, max), height_in(min, max)
- weight(w), weight_fill(w, fill)
- padding(all) / padding(h, v) / padding(l, t, r, b), padding_xy(h, v), padding_symmetric(h, v), padding_horizontal(h), padding_vertical(v), padding_each(l, t, r, b)
- offset(x, y), clip_to_bounds(), z_index(z), shadow(elevation)
- background(color_or_brush), background_brush(brush, radius?), rounded_corners(r), rounded_corner_shape(tl, tr, br, bl), border(width, color_or_brush, radius?)
- alpha(a), scale(s), scale_xy(sx, sy), rotate(deg), graphics_layer(sx, sy, rot_z, tx, ty, alpha, shadow?)
- clickable(|| { ... }), clickable_xy(|x, y| { ... }), clickable_on_press(|| { ... })
- vertical_scroll(scroll), horizontal_scroll(scroll)
- draw_behind(|c| { ... }), draw_with_content(|c| { ... })

Colors, Brushes, Layout, TextStyle:
- Color.rgb(r,g,b), Color.rgba(r,g,b,a), Color.hex("#rrggbb"|"#rrggbbaa"), Color.hsv(h,s,v,a?), Color.lerp(a,b,t), c.alpha(a)
- Color.white, black, transparent, red, green, blue, cyan, amber, violet, rose, emerald, slate
- Color.label, secondary, card, line, control, accent follow Light and Dark. The window has the background of the desktop look, so use Color.label for text
- Brush.solid(c), Brush.linear([c..]), Brush.linear_range([c..], x0, y0, x1, y1), Brush.vertical([c..]), Brush.horizontal([c..]), Brush.radial([c..], cx, cy, r), Brush.sweep([c..], cx, cy)
- Arrangement.start, end, center, space_between, space_around, space_evenly, spaced_by(dp)
- Alignment.top_start, top_center, top_end, center_start, center, center_end, bottom_start, bottom_center, bottom_end, start, center_horizontally, end, top, center_vertically, bottom
- TextStyle(size_sp, color, weight?)

Composables:
- Column(modifier?, arrangement?, alignment?, || { ... })
- Row(modifier?, arrangement?, alignment?, || { ... })
- Box(modifier?, alignment?, || { ... })
- Card / Surface(modifier?, bg_color?, border_color?, radius?, || { ... })
- Spacer(modifier_or_dp), Divider(modifier?, color?, thickness?)
- Text(str, modifier?, style_or_color?, size?)
- Button("label", modifier?, bg_color?, radius?, || on_click) or Button(modifier, || on_click, || content)
- TextField(text_state, modifier?, style?)
- ProgressBar(progress_0_to_1, modifier?, accent?, track?, height?)
- Slider(value, |v| { ... }, modifier?, min?, max?, width?, accent?)
- Switch(checked, |b| { ... }, modifier?, accent?)
- Checkbox(checked, |b| { ... }, "label"?, modifier?, accent?)
- Canvas(modifier, |c| { ... })  // c.width(), c.height(), rect(x,y,w,h,paint), round_rect(x,y,w,h,r,paint), stroke_rect(x,y,w,h,w,paint), stroke_round_rect(x,y,w,h,r,w,paint), circle(cx,cy,r,paint), stroke_circle(cx,cy,r,w,paint), line(x0,y0,x1,y1,w,paint), draw_content()
- LazyColumn(count, modifier?, spacing?, |i| { ... })
"##;
