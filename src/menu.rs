//! The menu bar: File, Edit, View, World, Window and Help, with the
//! Model / Render switch and the project's name beside them. Every item
//! pushes a `Command`, the same ones the panels, hotkeys and command
//! palette use, so the menu adds no behavior of its own; it only shows what
//! applies right now (greyed out otherwise) with its shortcut.
//!
//! The Help windows (guides, shortcuts, About) and the Revert confirmation
//! live here too.

use std::path::{Path, PathBuf};

use egui::Ui;

use crate::app::EditState;
use crate::gpu::Renderer;
use crate::outline::TreeOp;
use crate::scene::{Mode, Projection, Scene};
use crate::ui::{Command, Display, Help, Op, Panel, View};

/// What the bar needs to know to enable, check and name its items.
pub struct Bar<'a> {
    pub r: &'a Renderer,
    pub scene: &'a Scene,
    pub ed: &'a EditState,
    /// Model (true) or Render; the switch changes it.
    pub modeling: &'a mut bool,
    /// The project's name, with a dot when there are unsaved changes.
    pub name: &'a str,
    /// (can undo, can redo).
    pub history: (bool, bool),
    /// The camera is in the isometric view.
    pub iso: bool,
}

/// How many projects Open Recent lists.
const RECENT: usize = 10;

pub fn bar(ui: &mut Ui, b: Bar, cmds: &mut Vec<Command>) {
    egui::MenuBar::new().ui(ui, |ui| {
        ui.menu_button("File", |ui| file_menu(ui, &b, cmds));
        ui.menu_button("Edit", |ui| edit_menu(ui, &b, cmds));
        ui.menu_button("View", |ui| view_menu(ui, &b, cmds));
        ui.menu_button("World", |ui| world_menu(ui, &b, cmds));
        ui.menu_button("Window", |ui| window_menu(ui, &b, cmds));
        ui.menu_button("Help", |ui| help_menu(ui, &b, cmds));
        ui.separator();
        ui.selectable_value(b.modeling, true, "Model").on_hover_text("Edit voxels [F1]");
        ui.selectable_value(b.modeling, false, "Render").on_hover_text("Path trace the scene [F1]");
        ui.separator();
        ui.label(egui::RichText::new(b.name).strong());
    });
}

/// A menu item: `label` with `keys` at the right, greyed out unless
/// `enabled`; clicking pushes `cmd`.
fn item(ui: &mut Ui, cmds: &mut Vec<Command>, label: &str, keys: &str, enabled: bool, cmd: Command) {
    if ui.add_enabled(enabled, egui::Button::new(label).shortcut_text(keys)).clicked() {
        cmds.push(cmd);
    }
}

/// A menu item with a checkmark showing `on`; clicking pushes `cmd`, which
/// toggles it.
fn check(ui: &mut Ui, cmds: &mut Vec<Command>, label: &str, keys: &str, enabled: bool, on: bool, cmd: Command) {
    let mut v = on;
    let keys = egui::RichText::new(keys).weak();
    let w = egui::Checkbox::new(&mut v, (label, egui::Atom::grow(), keys));
    if ui.add_enabled(enabled, w).clicked() {
        cmds.push(cmd);
    }
}

/// A menu item that is one of a set (the camera): a dot when `on`.
fn radio(ui: &mut Ui, cmds: &mut Vec<Command>, label: &str, on: bool, cmd: Command) {
    if ui.radio(on, label).clicked() && !on {
        cmds.push(cmd);
    }
}

fn stem(p: &Path) -> String {
    p.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The workspace's projects, most recently changed first.
fn recent(projects: &[PathBuf]) -> Vec<PathBuf> {
    let mut v: Vec<(std::time::SystemTime, &PathBuf)> =
        projects.iter().map(|p| (std::fs::metadata(p).and_then(|m| m.modified()).unwrap_or(std::time::SystemTime::UNIX_EPOCH), p)).collect();
    v.sort_by_key(|a| std::cmp::Reverse(a.0));
    v.into_iter().take(RECENT).map(|(_, p)| p.clone()).collect()
}

fn file_menu(ui: &mut Ui, b: &Bar, cmds: &mut Vec<Command>) {
    let ed = b.ed;
    ui.set_min_width(240.0);
    item(ui, cmds, "New Project", "Ctrl+P", true, Command::New);
    item(ui, cmds, "Open…", "Ctrl+O", true, Command::Open);
    ui.menu_button("Open Recent", |ui| {
        ui.set_min_width(200.0);
        let list = recent(&ed.projects);
        if list.is_empty() {
            ui.add_enabled(false, egui::Button::new("No projects in the workspace yet"));
        }
        for p in list {
            let current = ed.source.as_deref() == Some(p.as_path());
            if ui.add(egui::Button::new(stem(&p)).selected(current)).on_hover_text(p.display().to_string()).clicked() {
                cmds.push(Command::OpenPath(p));
            }
        }
    });
    ui.menu_button("Open Sample", |ui| {
        ui.set_min_width(200.0);
        if ed.samples.is_empty() {
            ui.add_enabled(false, egui::Button::new("MagicaVoxel's samples weren't found"));
        }
        egui::ScrollArea::vertical().max_height(400.0).show(ui, |ui| {
            for p in &ed.samples {
                let current = ed.source.as_deref() == Some(p.as_path());
                if ui.add(egui::Button::new(stem(p)).selected(current)).clicked() {
                    cmds.push(Command::OpenPath(p.clone()));
                }
            }
        });
    });
    ui.separator();
    item(ui, cmds, "Import…", "Ctrl+Shift+O", true, Command::ImportPick);
    item(ui, cmds, "Import Animation Clips…", "", true, Command::ImportAnimation(None));
    ui.separator();
    item(ui, cmds, "Save", "Ctrl+S", true, Command::Save);
    item(ui, cmds, "Save As…", "Ctrl+Shift+S", true, Command::SaveAs);
    let can_revert = ed.dirty.is_dirty() && ed.save_path.is_file();
    item(ui, cmds, "Revert to Saved", "", can_revert, Command::Revert);
    ui.separator();
    ui.menu_button("Export", |ui| {
        ui.set_min_width(260.0);
        for f in std::iter::once(crate::export::Format::Gltf).chain(crate::export::Format::ALL) {
            let about = f.hint().split_once(" : ").map(|(_, h)| h).unwrap_or(f.hint());
            let about = about.strip_prefix("Export ").unwrap_or(about);
            let about = about.split_once(';').map_or(about, |(a, _)| a).trim_end();
            let label = format!("{}  \u{2013}  {about}", f.name());
            if ui.button(label).on_hover_text(f.hint()).clicked() {
                cmds.push(Command::Export(f));
            }
        }
    });
    ui.separator();
    let reveal = if cfg!(target_os = "macos") {
        "Reveal in Finder"
    } else if cfg!(windows) {
        "Show in Explorer"
    } else {
        "Show in File Manager"
    };
    item(ui, cmds, reveal, "", true, Command::Reveal);
    ui.separator();
    item(ui, cmds, "Preferences…", "Ctrl+,", true, Command::Preferences);
    item(ui, cmds, "Quit voxely", "", true, Command::Quit);
}

fn edit_menu(ui: &mut Ui, b: &Bar, cmds: &mut Vec<Command>) {
    let (scene, ed) = (b.scene, b.ed);
    let editing = matches!(scene.mode, Mode::Edit(_));
    let world = b.r.modeling && !editing;
    let picked = !scene.picked.is_empty();
    ui.set_min_width(220.0);
    item(ui, cmds, "Undo", "Ctrl+Z", b.history.0, Command::Undo);
    item(ui, cmds, "Redo", "Ctrl+Y", b.history.1, Command::Redo);
    ui.separator();
    let what = if editing { "Voxels" } else { "Objects" };
    item(ui, cmds, "Cut", "Ctrl+X", editing, Command::Cut);
    item(ui, cmds, "Copy", "Ctrl+C", editing || (world && picked), Command::Copy);
    let can_paste = editing || (world && !ed.part_clipboard.is_empty());
    item(ui, cmds, "Paste", "Ctrl+V", can_paste, Command::Paste);
    item(ui, cmds, "Delete", "Delete", editing || (world && picked), Command::Op(Op::Clear));
    ui.separator();
    item(ui, cmds, &format!("Select All {what}"), "Ctrl+A", editing || world, Command::SelectAll);
    item(ui, cmds, "Invert Selection", "Ctrl+I", editing || world, Command::SelectInvert);
    item(ui, cmds, "Deselect", "Ctrl+D", editing || world, Command::SelectNone);
    ui.separator();
    let palette_undo = crate::palette_lib::can_undo(scene, &ed.editor);
    item(ui, cmds, "Undo Palette Change", "", palette_undo, Command::Palette(crate::palette_lib::Cmd::Undo));
}

fn view_menu(ui: &mut Ui, b: &Bar, cmds: &mut Vec<Command>) {
    let (r, ed) = (b.r, b.ed);
    ui.set_min_width(240.0);
    let current = if b.iso {
        Some(View::Isometric)
    } else {
        match r.settings.projection {
            Projection::Perspective if ed.free_look => Some(View::Free),
            Projection::Perspective => Some(View::Perspective),
            Projection::Orthographic => Some(View::Orthographic),
            // The render-only projections aren't a menu choice: no dot.
            _ => None,
        }
    };
    for (v, label) in [
        (View::Perspective, "Perspective"),
        (View::Free, "Free Camera (WASD to move)"),
        (View::Orthographic, "Orthographic"),
        (View::Isometric, "Isometric"),
    ] {
        radio(ui, cmds, label, current == Some(v), Command::SetView(v));
    }
    ui.separator();
    item(ui, cmds, "Reset Camera", "F12", true, Command::ResetCamera);
    item(ui, cmds, "Focus on Selection", "5", true, Command::Focus);
    ui.separator();
    let options = r.modeler.as_ref().filter(|_| r.modeling).map(|m| &m.options);
    let on = |f: fn(&crate::modeler::ModelerOptions) -> bool| options.is_some_and(f);
    for (d, label, keys, state) in [
        (Display::Others, "Other Models While Editing", "Ctrl+B", on(|o| o.others)),
        (Display::Edge, "Voxel Edges", "Ctrl+E", on(|o| o.edge)),
        (Display::Grid, "Grid", "Ctrl+G", on(|o| o.grid)),
        (Display::Frame, "Frame Lines Every 10 Voxels", "Ctrl+F", on(|o| o.frame)),
        (Display::Ao, "Ambient Occlusion", "", on(|o| o.ao)),
        (Display::Shadow, "Shadows", "Ctrl+W", on(|o| o.shadow)),
        (Display::Wire, "Model Boxes in World Mode", "Ctrl+M", on(|o| o.wire)),
        (Display::CanvasBox, "Canvas Box While Editing", "", on(|o| o.canvas_box)),
    ] {
        check(ui, cmds, label, keys, options.is_some(), state, Command::ToggleDisplay(d));
    }
    ui.separator();
    item(ui, cmds, "Bigger Interface", "Ctrl+=", true, Command::UiScale(1));
    item(ui, cmds, "Smaller Interface", "Ctrl+-", true, Command::UiScale(-1));
    item(ui, cmds, "Interface at 100%", "Ctrl+0", true, Command::UiScale(0));
    ui.separator();
    item(ui, cmds, "Save a PNG Snapshot of the View", "6", true, Command::Snapshot);
}

fn world_menu(ui: &mut Ui, b: &Bar, cmds: &mut Vec<Command>) {
    let scene = b.scene;
    let editing = matches!(scene.mode, Mode::Edit(_));
    let world = b.r.modeling && !editing;
    let w = &scene.world;
    let picked = &scene.picked;
    let any = world && !picked.is_empty();
    let one = if world { picked.first().copied().filter(|_| picked.len() == 1) } else { None };
    let name = one.map(|id| w.label(id));
    ui.set_min_width(240.0);
    if !b.r.modeling {
        ui.weak("Switch to Model to arrange the world");
        ui.separator();
    }
    item(ui, cmds, "New Empty Model", "Ctrl+N", world, Command::Tree(TreeOp::New));
    item(ui, cmds, "Duplicate", "Ctrl+C, Ctrl+V", any, Command::Tree(TreeOp::Duplicate));
    item(ui, cmds, "Group", "Ctrl+R", any, Command::Tree(TreeOp::Group));
    let has_group = any && picked.iter().any(|&p| w.node(p).is_some_and(|n| n.is_group()));
    item(ui, cmds, "Ungroup", "Ctrl+Shift+R", has_group, Command::Tree(TreeOp::Ungroup));
    item(ui, cmds, "Hide", "Ctrl+H", any, Command::Tree(TreeOp::Hide(true)));
    item(ui, cmds, "Show All", "Ctrl+Shift+H", world, Command::Tree(TreeOp::Hide(false)));
    item(ui, cmds, "Delete", "Delete", any, Command::Tree(TreeOp::Delete));
    ui.separator();
    item(ui, cmds, "Add a Humanoid Rig", "", world, Command::Tree(TreeOp::AddRig(false)));
    item(ui, cmds, "Add a Four-Legged Rig", "", world, Command::Tree(TreeOp::AddRig(true)));
    ui.separator();
    if editing {
        item(ui, cmds, "Back to the World", "Tab", true, Command::ToggleWorld);
    } else {
        let label = name.as_ref().map_or("Edit the Picked Model".to_string(), |n| format!("Edit {n}"));
        item(ui, cmds, &label, "Tab", one.is_some(), one.map_or(Command::ToggleWorld, Command::EditPart));
    }
    let can_enter = one.is_some_and(|id| w.node(id).is_some_and(|n| !n.children().is_empty()));
    let label = name.as_ref().filter(|_| can_enter).map_or("Go Inside the Group".to_string(), |n| format!("Go Inside {n}"));
    item(ui, cmds, &label, "", can_enter, Command::Tree(TreeOp::Enter(one.unwrap_or(crate::world::ROOT))));
    let inside = world && scene.inside != crate::world::ROOT;
    let up = w.node(scene.inside).and_then(|n| n.parent).unwrap_or(crate::world::ROOT);
    item(ui, cmds, "Back Out (Up One Level)", "Esc", inside, Command::Tree(TreeOp::Enter(up)));
}

fn window_menu(ui: &mut Ui, b: &Bar, cmds: &mut Vec<Command>) {
    let ed = b.ed;
    ui.set_min_width(220.0);
    check(ui, cmds, "Timeline", "", true, ed.timeline.open, Command::TogglePanel(Panel::Timeline));
    check(ui, cmds, "Agents", "", true, ed.agent.open, Command::TogglePanel(Panel::Agents));
    check(ui, cmds, "Palette Library", "", true, ed.palette.library_open, Command::TogglePanel(Panel::PaletteLibrary));
    check(ui, cmds, "Reference Picture", "", b.r.modeling, ed.backdrop.open, Command::ToggleReference);
    ui.separator();
    item(ui, cmds, "Command Palette", "Ctrl+K", true, Command::CommandPalette);
}

fn help_menu(ui: &mut Ui, b: &Bar, cmds: &mut Vec<Command>) {
    ui.set_min_width(220.0);
    ui.menu_button("Voxely Guides", |ui| {
        ui.set_min_width(260.0);
        for (i, (_, summary, _)) in crate::control::guide::topics().iter().enumerate() {
            let (title, _) = summary.split_once(':').unwrap_or((summary, ""));
            if ui.button(title).on_hover_text(*summary).clicked() {
                cmds.push(Command::Help(Help::Guide(i)));
            }
        }
    });
    item(ui, cmds, "Keyboard Shortcuts", "", true, Command::Help(Help::Shortcuts));
    ui.separator();
    if ui.button("Check for Updates Now").clicked() {
        crate::update::check_now();
        cmds.push(Command::Help(Help::About));
    }
    if ui.button("Release Notes").clicked() {
        crate::update::open_url(&format!("https://github.com/{}/releases", crate::update::REPO));
    }
    if ui.button("Report an Issue").clicked() {
        crate::update::open_url(&format!("https://github.com/{}/issues/new", crate::update::REPO));
    }
    ui.separator();
    let _ = b;
    item(ui, cmds, "About voxely", "", true, Command::Help(Help::About));
}

// ---------------------------------------------------------------- windows

/// The Help windows, whichever is open.
pub fn windows(ctx: &egui::Context, ed: &mut EditState) {
    let Some(help) = ed.help else { return };
    let mut open = true;
    match help {
        Help::Guide(topic) => guide_window(ctx, &mut open, &mut ed.help, topic),
        Help::Shortcuts => shortcuts_window(ctx, &mut open),
        Help::About => about_window(ctx, &mut open),
    }
    if !open {
        ed.help = None;
    }
}

fn guide_window(ctx: &egui::Context, open: &mut bool, help: &mut Option<Help>, topic: usize) {
    let topics = crate::control::guide::topics();
    egui::Window::new("Voxely Guides").open(open).default_size([720.0, 480.0]).show(ctx, |ui| {
        ui.weak("The craft guidance agents read before building; it applies just as well by hand.");
        ui.separator();
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(150.0);
                for (i, (_, summary, _)) in topics.iter().enumerate() {
                    let (title, _) = summary.split_once(':').unwrap_or((summary, ""));
                    if ui.selectable_label(i == topic, title).on_hover_text(*summary).clicked() {
                        *help = Some(Help::Guide(i));
                    }
                }
            });
            ui.separator();
            // The list is laid out sideways; the text goes down the rest.
            ui.vertical(|ui| {
                egui::ScrollArea::vertical().id_salt(topic).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    if let Some((_, summary, body)) = topics.get(topic) {
                        ui.label(egui::RichText::new(*summary).strong());
                        ui.add_space(6.0);
                        ui.add(egui::Label::new(*body).wrap());
                    }
                });
            });
        });
    });
}

/// Every key the window answers to, by area. "Ctrl" is Cmd on a Mac.
const SHORTCUTS: &[(&str, &[(&str, &str)])] = &[
    (
        "File",
        &[
            ("Ctrl+P", "New project"),
            ("Ctrl+O", "Open"),
            ("Ctrl+Shift+O", "Import a file"),
            ("Ctrl+S", "Save"),
            ("Ctrl+Shift+S", "Save as"),
            ("Ctrl+,", "Preferences"),
            ("Ctrl+K", "Command palette"),
        ],
    ),
    (
        "Edit",
        &[
            ("Ctrl+Z", "Undo"),
            ("Ctrl+Y, Ctrl+Shift+Z", "Redo"),
            ("Ctrl+X / Ctrl+C / Ctrl+V", "Cut / copy / paste"),
            ("Delete, Backspace", "Clear the selection (World: delete the picked objects)"),
            ("Ctrl+A / Ctrl+D / Ctrl+I", "Select all / none / invert"),
        ],
    ),
    (
        "Modes",
        &[
            ("F1", "Model or Render"),
            ("Tab", "Edit the picked model, or back to the World"),
            ("Esc", "Back out of a group; cancel"),
        ],
    ),
    (
        "Brushes and tools",
        &[
            ("V / F / B / P", "Voxel / Face / Box / Pattern brush"),
            ("M / N", "Marquee / Region select"),
            ("F5 / F6 / F7", "Mirror X / Y / Z"),
            ("U / I", "Full / Fill"),
            ("Alt+click", "Pick a color"),
        ],
    ),
    (
        "World",
        &[
            ("Ctrl+N", "New empty model"),
            ("Ctrl+R / Ctrl+Shift+R", "Group / ungroup"),
            ("Ctrl+H / Ctrl+Shift+H", "Hide / show all"),
            ("Arrows, PageUp, PageDown", "Move the picked objects a voxel"),
            ("+ / -", "Turn about Z"),
            ("9 / 0", "Turn about X"),
            ("Double-click", "Edit that model"),
        ],
    ),
    (
        "View",
        &[
            ("F12", "Reset the camera"),
            ("5", "Focus on the selection or model"),
            ("6", "PNG snapshot of the view"),
            ("Ctrl+G / Ctrl+F / Ctrl+E", "Grid / frame / edges"),
            ("Ctrl+B / Ctrl+W / Ctrl+M", "Other models / shadows / model boxes"),
            ("Ctrl+= / Ctrl+- / Ctrl+0", "Bigger / smaller / 100% interface"),
            ("Right drag", "Rotate the view"),
            ("Middle drag", "Pan"),
            ("Wheel", "Zoom"),
            ("W A S D", "Move (free camera)"),
        ],
    ),
    ("Animation", &[("/", "Play or pause"), (". / ,", "Next / previous frame")]),
];

fn shortcuts_window(ctx: &egui::Context, open: &mut bool) {
    egui::Window::new("Keyboard Shortcuts").open(open).default_size([520.0, 560.0]).show(ctx, |ui| {
        ui.weak(if cfg!(target_os = "macos") { "Ctrl is Cmd on a Mac." } else { "Mouse buttons: left draws or picks, right rotates, middle pans." });
        egui::ScrollArea::vertical().show(ui, |ui| {
            for (area, keys) in SHORTCUTS {
                ui.add_space(8.0);
                ui.label(egui::RichText::new(*area).strong());
                egui::Grid::new(area).num_columns(2).spacing([24.0, 2.0]).show(ui, |ui| {
                    for (k, what) in *keys {
                        ui.label(egui::RichText::new(*k).monospace());
                        ui.label(*what);
                        ui.end_row();
                    }
                });
            }
        });
    });
}

fn about_window(ctx: &egui::Context, open: &mut bool) {
    egui::Window::new("About voxely").open(open).collapsible(false).resizable(false).show(ctx, |ui| {
        ui.set_width(340.0);
        ui.heading(format!("voxely {}", crate::update::VERSION));
        ui.label("A MagicaVoxel-style voxel editor and path tracer, for people and agents.");
        ui.add_space(6.0);
        ui.label(crate::update::describe());
        if matches!(crate::update::state(), crate::update::State::Checking | crate::update::State::Downloading(_)) {
            ui.ctx().request_repaint_after(std::time::Duration::from_secs(1));
        }
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui.small_button("Check for updates").clicked() {
                crate::update::check_now();
            }
            if ui.link("Releases").clicked() {
                crate::update::open_url(&format!("https://github.com/{}/releases", crate::update::REPO));
            }
            if ui.link("Source").clicked() {
                crate::update::open_url(&format!("https://github.com/{}", crate::update::REPO));
            }
        });
    });
}

/// Ask before throwing away unsaved changes for the file's saved version.
pub fn confirm_revert(ctx: &egui::Context, ed: &mut EditState, cmds: &mut Vec<Command>) {
    if !ed.confirm_revert {
        return;
    }
    let name = ed.name();
    let mut keep = true;
    egui::Modal::new(egui::Id::unique("confirm_revert")).show(ctx, |ui| {
        ui.set_width(300.0);
        ui.heading(format!("Revert \u{201c}{name}\u{201d}?"));
        ui.add_space(4.0);
        ui.label("The changes since the last save are lost, and can't be undone.");
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let revert = egui::Button::new(egui::RichText::new("Revert").color(egui::Color32::WHITE)).fill(egui::Color32::from_rgb(170, 40, 40));
            if ui.add(revert).clicked() {
                cmds.push(Command::RevertConfirmed);
                keep = false;
            }
            if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                keep = false;
            }
        });
    });
    if !keep {
        ed.confirm_revert = false;
    }
}

/// Show `path` in the platform's file manager (selected, where it can be).
pub fn reveal(path: &Path) {
    use std::process::Command as Proc;
    let _ = if cfg!(target_os = "macos") {
        Proc::new("/usr/bin/open").arg("-R").arg(path).spawn()
    } else if cfg!(windows) {
        Proc::new("explorer").arg(format!("/select,{}", path.display())).spawn()
    } else {
        Proc::new("xdg-open").arg(path.parent().unwrap_or(path)).spawn()
    };
}
