use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranpose::prelude::*;

use cranos_runtime::cranscript::{Val, invoke_closure_hosted};
use cranos_shell::theme::palette;

use super::super::host_core::{ComposeHost, HostBackend};
use super::super::store::{IDX_MASK, TAG_SCROLL, tag_id};

impl ComposeHost<'_> {
    pub(super) fn builtin_key(&mut self, args: &[Val]) -> Result<Val, String> {
        self.require_compose("key")?;
        let Some(cl) = args.get(1).and_then(Val::as_closure) else {
            return Err(String::from("key(id, || { ... })"));
        };
        match args.first() {
            Some(Val::Str(s)) => self.arena.borrow_mut().push_key_str(s),
            Some(Val::Int(i)) => self.arena.borrow_mut().push_key_i64(*i),
            Some(other) => {
                let seg = other.to_display();
                self.arena.borrow_mut().push_key_str(&seg);
            }
            None => self.arena.borrow_mut().push_key_str(""),
        }
        let out = if self.is_headless() {
            self.run_headless_closure(&cl, Vec::new())
                .map(|_| Val::Null)
        } else {
            let nk = self.arena.borrow_mut().next_node_key();
            let host = self.live_child();
            cranpose::key(nk, move || {
                host.invoke_content_closure(cl.clone());
            });
            Ok(Val::Null)
        };
        self.arena.borrow_mut().pop_key_seg();
        out
    }

    pub(super) fn builtin_column(&mut self, args: &[Val]) -> Result<Val, String> {
        self.require_compose("Column")?;
        let (modifier, arr, align, content) = self.parse_container_args(args);
        if let HostBackend::Headless(h) = &mut self.backend {
            h.node_count += 1;
            if let Some(ref cl) = content {
                self.run_headless_closure(cl, Vec::new()).map(|_| Val::Null)
            } else {
                Ok(Val::Null)
            }
        } else {
            let spec = ColumnSpec {
                vertical_arrangement: arr,
                horizontal_alignment: align.horizontal,
            };
            let nk = self.arena.borrow_mut().next_node_key();
            let host = self.live_child();
            cranpose::key(nk, move || {
                Column(modifier.clone(), spec, move || {
                    if let Some(ref cl) = content {
                        host.invoke_content_closure(cl.clone());
                    }
                });
            });
            Ok(Val::Null)
        }
    }

    pub(super) fn builtin_row(&mut self, args: &[Val]) -> Result<Val, String> {
        self.require_compose("Row")?;
        let (modifier, arr, align, content) = self.parse_container_args(args);
        if let HostBackend::Headless(h) = &mut self.backend {
            h.node_count += 1;
            if let Some(ref cl) = content {
                self.run_headless_closure(cl, Vec::new()).map(|_| Val::Null)
            } else {
                Ok(Val::Null)
            }
        } else {
            let spec = RowSpec {
                horizontal_arrangement: arr,
                vertical_alignment: align.vertical,
            };
            let nk = self.arena.borrow_mut().next_node_key();
            let host = self.live_child();
            cranpose::key(nk, move || {
                Row(modifier.clone(), spec, move || {
                    if let Some(ref cl) = content {
                        host.invoke_content_closure(cl.clone());
                    }
                });
            });
            Ok(Val::Null)
        }
    }

    pub(super) fn builtin_box(&mut self, args: &[Val]) -> Result<Val, String> {
        self.require_compose("Box")?;
        let (modifier, _, align, content) = self.parse_container_args(args);
        if let HostBackend::Headless(h) = &mut self.backend {
            h.node_count += 1;
            if let Some(ref cl) = content {
                self.run_headless_closure(cl, Vec::new()).map(|_| Val::Null)
            } else {
                Ok(Val::Null)
            }
        } else {
            let spec = BoxSpec {
                content_alignment: align,
                propagate_min_constraints: false,
            };
            let nk = self.arena.borrow_mut().next_node_key();
            let host = self.live_child();
            cranpose::key(nk, move || {
                Box(modifier.clone(), spec, move || {
                    if let Some(ref cl) = content {
                        host.invoke_content_closure(cl.clone());
                    }
                });
            });
            Ok(Val::Null)
        }
    }

    pub(super) fn builtin_card_or_surface(
        &mut self,
        name: &str,
        args: &[Val],
    ) -> Result<Val, String> {
        self.require_compose(name)?;
        let (mut modifier, bg, border, radius, content) = {
            let a = self.arena.borrow();
            let mut m = Modifier::empty();
            let mut first_col = None;
            let mut second_col = None;
            let mut rad = 12.0f32;
            let mut cl = None;
            for v in args.iter() {
                if let Some(mv) = a.get_mod(v) {
                    m = mv;
                } else if let Some(c) = a.get_color(v) {
                    if first_col.is_none() {
                        first_col = Some(c);
                    } else if second_col.is_none() {
                        second_col = Some(c);
                    }
                } else if let Some(c) = v.as_closure() {
                    cl = Some(c);
                } else if let Ok(r) = v.as_f32() {
                    rad = r;
                }
            }
            let bg = first_col.unwrap_or(palette().group);
            let bd = second_col.unwrap_or(palette().separator);
            (m, bg, bd, rad, cl)
        };
        if let HostBackend::Headless(h) = &mut self.backend {
            h.node_count += 1;
            if let Some(ref cl) = content {
                self.run_headless_closure(cl, Vec::new()).map(|_| Val::Null)
            } else {
                Ok(Val::Null)
            }
        } else {
            modifier = modifier
                .background(bg)
                .rounded_corners(radius)
                .border(1.0, border, RoundedCornerShape::uniform(radius))
                .padding(12.0);
            let nk = self.arena.borrow_mut().next_node_key();
            let host = self.live_child();
            cranpose::key(nk, move || {
                Box(modifier.clone(), BoxSpec::default(), move || {
                    if let Some(ref cl) = content {
                        host.invoke_content_closure(cl.clone());
                    }
                });
            });
            Ok(Val::Null)
        }
    }

    pub(super) fn builtin_spacer(&mut self, args: &[Val]) -> Result<Val, String> {
        self.require_compose("Spacer")?;
        let modifier = match args.first() {
            Some(v) => {
                let m = self.arena.borrow().get_mod(v);
                match m {
                    Some(mv) => mv,
                    None => {
                        let sz = v.as_f32().unwrap_or(8.0);
                        Modifier::empty().size_points(sz, sz)
                    }
                }
            }
            None => Modifier::empty().size_points(8.0, 8.0),
        };
        if let HostBackend::Headless(h) = &mut self.backend {
            h.node_count += 1;
        } else {
            let nk = self.arena.borrow_mut().next_node_key();
            cranpose::key(nk, move || {
                Spacer(modifier.clone());
            });
        }
        Ok(Val::Null)
    }

    pub(super) fn builtin_divider(&mut self, args: &[Val]) -> Result<Val, String> {
        self.require_compose("Divider")?;
        let (mut modifier, color, thick) = {
            let a = self.arena.borrow();
            let mut m = Modifier::empty().fill_max_width();
            let mut col = palette().separator;
            let mut t = 1.0f32;
            for v in args.iter() {
                if let Some(mv) = a.get_mod(v) {
                    m = mv;
                } else if let Some(c) = a.get_color(v) {
                    col = c;
                } else if let Ok(tv) = v.as_f32() {
                    t = tv;
                }
            }
            (m, col, t)
        };
        if let HostBackend::Headless(h) = &mut self.backend {
            h.node_count += 1;
        } else {
            modifier = modifier.height(thick).background(color);
            let nk = self.arena.borrow_mut().next_node_key();
            cranpose::key(nk, move || {
                Spacer(modifier.clone());
            });
        }
        Ok(Val::Null)
    }

    pub(super) fn builtin_lazy_column(&mut self, args: &[Val]) -> Result<Val, String> {
        self.require_compose("LazyColumn")?;
        let count = args
            .first()
            .and_then(|v| v.as_i64().ok())
            .unwrap_or(0)
            .clamp(0, 500) as usize;
        let modifier = args
            .iter()
            .find_map(|v| self.arena.borrow().get_mod(v))
            .unwrap_or_else(|| Modifier::empty().fill_max_width());
        let spacing = args
            .iter()
            .skip(1)
            .find_map(|v| v.as_f32().ok())
            .unwrap_or(6.0);
        let Some(cl) = args.iter().find_map(Val::as_closure) else {
            return Err(String::from(
                "LazyColumn(count, modifier?, spacing?, |i| { ... })",
            ));
        };
        let sk = self.arena.borrow_mut().take_auto_key_scratch("lazy_scr");
        let scroll = match &mut self.backend {
            HostBackend::Headless(h) => {
                h.node_count += 1;
                if h.snap.scroll(&sk).is_none() {
                    h.snap.set_scroll(String::from(sk.as_str()), 0.0);
                }
                None
            }
            HostBackend::Live(live) => {
                let mut st = live.store.borrow_mut();
                let s = if let Some(h) = st.find_remember(&sk).and_then(|v| v.as_opaque()) {
                    st.scrolls[(h & IDX_MASK) as usize]
                } else {
                    let s = ScrollState::new(0.0);
                    let idx = st.scrolls.len();
                    st.scrolls.push(s);
                    st.put_remember(String::from(sk.as_str()), tag_id(TAG_SCROLL, idx));
                    s
                };
                Some(s)
            }
        };
        self.arena.borrow_mut().restore_key_scratch(sk);
        let Some(scroll) = scroll else {
            for i in 0..count.min(8) {
                self.arena.borrow_mut().push_key_index(i);
                let res = self.run_headless_closure(&cl, vec![Val::Int(i as i64)]);
                self.arena.borrow_mut().pop_key_seg();
                res?;
            }
            return Ok(Val::Null);
        };
        let nk = self.arena.borrow_mut().next_node_key();
        let host = self.live_child();
        cranpose::key(nk, move || {
            let cl_outer = cl.clone();
            let h = host.live_child();
            Column(
                modifier.clone().vertical_scroll(scroll, false),
                ColumnSpec {
                    vertical_arrangement: LinearArrangement::SpacedBy(spacing),
                    horizontal_alignment: HorizontalAlignment::Start,
                },
                move || {
                    for i in 0..count {
                        let cl_i = cl_outer.clone();
                        let mut hi = h.live_child();
                        cranpose::key(i as u64, move || {
                            hi.arena.borrow_mut().push_key_index(i);
                            if let Err(err) = invoke_closure_hosted(
                                &cl_i,
                                vec![Val::Int(i as i64)],
                                Rc::clone(&hi.budget),
                                &mut hi,
                            ) {
                                hi.arena.borrow_mut().record_error(err);
                            }
                            hi.arena.borrow_mut().pop_key_seg();
                        });
                    }
                },
            );
        });
        Ok(Val::Null)
    }
}
