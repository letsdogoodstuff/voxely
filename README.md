# voxely

A MagicaVoxel-style voxel editor and path tracer, written in Rust on wgpu, that AI agents can drive
too.

- Model in MagicaVoxel's layout and hotkeys, with its `.vox` files (parts, groups, layers and
  animation round-trip).
- Render with a built-in path tracer: materials (metal, glass, emissive, clouds), sky, fog, depth
  of field, denoising.
- Build scenes from parts with pivots, sockets and attachments, then animate them: keyframes,
  flipbook drawings, ready-made rigs and motions, and imported glTF clips.
- Import other voxel formats, meshes, heightmaps and pictures; export glTF for game engines, plus
  MagicaVoxel's formats.
- Let Claude Code, Codex or any [MCP](https://modelcontextprotocol.io) client build with you in
  the open window, or script it in JavaScript.

## Install

Download the file for your computer from the
[latest release](https://github.com/letsdogoodstuff/voxely/releases/latest). voxely needs a GPU
with Metal (macOS), Vulkan (Linux) or Direct3D 12 / Vulkan (Windows).

| | Download | Then |
|---|---|---|
| **macOS** 11+, Apple Silicon or Intel | `voxely-<version>-macos.dmg` | Open it and drag voxely to Applications. |
| **Windows** 10+, x64 | `voxely-<version>-windows-x86_64.zip` | Unzip it somewhere you can write to (your user folder, not Program Files) and run `voxely\voxely.exe`. |
| **Linux** x64, glibc 2.35+ (Ubuntu 22.04+, Debian 12+, Fedora 36+) | `voxely-<version>-linux-x86_64.tar.gz` | Unpack it and run `./install.sh`, which puts voxely in `~/.local/bin` and your app menu (`./install.sh --uninstall` removes it). Or run `./voxely` from the folder. |

Releases aren't code-signed yet, so the first launch asks for permission:

- **macOS**: open voxely once, then click **Open Anyway** in System Settings > Privacy & Security
  (or run `xattr -dr com.apple.quarantine /Applications/voxely.app`).
- **Windows**: SmartScreen says it protected your PC; click **More info**, then **Run anyway**.

### Updates

voxely checks GitHub for a new release when it starts and once a day. It downloads it in the
background, checks it against GitHub's checksum, puts it in place of the installed copy and shows
**Restart for voxely x.y.z** in the status bar. Turn this off, or check now, in Preferences.
`voxely update` installs the latest release from a terminal, and `voxely --version` prints the
version. A copy that can't replace itself (still on the disk image, or in a folder you can't write
to) links to the release page instead. Builds from source never update themselves.

## Getting started

Open voxely (from Applications on macOS, `voxely.exe` on Windows, the app menu on Linux). It opens your newest project, or
a new one. Projects live in `~/Documents/voxely` (see [Projects](#projects)).

The menu bar (File, Edit, View, World, Window, Help) has every command with its shortcut; items
that don't apply right now are greyed out. **Ctrl+K** (Cmd+K on macOS) opens the command palette:
type a few letters of any command, project, sample or export format, arrow to it and press Enter.
**File ▸ Preferences…** sets the interface scale, autosave and updates. **Help** has the voxel-art
guides, a keyboard shortcut list and the version. `voxely --help` lists every option and hotkey.

From a terminal:

```sh
voxely path/to/model.vox     # open a model
voxely --new                 # start from a 40x40x40 block
voxely --help                # all options and controls
```

## Building from source

You need [Rust](https://rustup.rs) (stable) and a C compiler: Xcode's command line tools on macOS,
`build-essential` (or your distribution's equivalent) on Linux, and the Visual Studio C++ build
tools on Windows.

```sh
git clone https://github.com/letsdogoodstuff/voxely
cd voxely
cargo build --release
./target/release/voxely
```

[CONTRIBUTING.md](CONTRIBUTING.md) covers tests, pull requests and making releases.

## Driving voxely from an agent (MCP)

`voxely mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server on stdio.
Agents such as Claude Code or Codex can use it to build, edit, light and render models.

- If a voxely window is open, every call goes to that window, so you can watch the
  agent work (and keep editing by hand).
- Otherwise it runs headless in the MCP process. The scene lives until the client
  disconnects, so ask the agent to `save_file`.

Before changing the agent instructions, guides or prompts, read
[docs/agent-build-quality.md](docs/agent-build-quality.md): what made agents' models
worse, and the house style that works.

### The Agents panel

Click **Agents** in the bottom bar to open the Agents panel under the 3D view:

- **Allow agents to control this window**: turn off to pause agents; their requests get a
  reply saying control is paused (instead of quietly working headless).
- Status (active, idle or paused) and the agent's recent actions, with failures in red.
- **Add to Claude Code** registers voxely for all your Claude Code sessions;
  **Copy command** and **Copy Codex config** copy the setup for a terminal or `~/.codex/config.toml`.

There is no server to start or stop: agents launch `voxely mcp` themselves for each session.
Agent edits go through normal undo, so Cmd+Z steps back through them.

### Where voxely is

The easiest setup is the Agents panel's buttons, which fill in this copy's path. By hand, the
program is:

| Installed from | Path |
|---|---|
| macOS app | `/Applications/voxely.app/Contents/MacOS/voxely` |
| Linux `install.sh` | `~/.local/bin/voxely` |
| Windows zip | where you unzipped it, e.g. `C:\Users\you\voxely\voxely.exe` |
| A source build | `target/release/voxely` in your clone |

Updates replace the program in place, so the path keeps working.

### Claude Code

```sh
claude mcp add --scope user voxely -- /Applications/voxely.app/Contents/MacOS/voxely mcp
```

In a clone of this repo, `.mcp.json` already registers `./target/release/voxely` for Claude Code
sessions started there (build it first with `cargo build --release`).

### Codex

Add to `~/.codex/config.toml`:

```toml
[mcp_servers.voxely]
command = "/Applications/voxely.app/Contents/MacOS/voxely"
args = ["mcp"]
```

### Other clients

Any MCP client that launches stdio servers works: run `voxely mcp`.

Options:
- `--headless`: never use an open window.
- `--assets <dir>`: MagicaVoxel's install folder, for its shaders, palettes and models.
  You can also set `VOXELY_ASSETS`.

### Projects

Projects live in a workspace folder, `~/Documents/voxely` (set `VOXELY_WORKSPACE` to change it).
Opened without a model, voxely opens the newest project there.
The window's Project column lists them under **My projects**, above MagicaVoxel's **Samples**, and
re-reads the folder every second, so projects an agent creates show up while you watch. Ctrl+S saves
the current project there; opening a sample and saving makes a copy, leaving the original alone.
Exports (the Export box at the bottom of the Project column) go to `<workspace>/export` by default.
Right-click a project under **My projects** to delete it: after you confirm, the `.vox` (and any
references saved with it) moves to the Trash. Samples can't be deleted from the list.

## Importing

**File ▸ Import…** (Ctrl+Shift+O), or dropping a file on the window, opens the Import
window. Pick how to read the file, then **Add as parts** (to the right of the scene, one undo step,
grouped when the file holds several models) or **New project** (named after the file, with a
palette made from its colors). Added parts put their colors into unused palette slots, or match the
nearest palette colors once those run out (or when that option is off).

| Source | Reads |
|---|---|
| Voxel formats | Qubicle `.qb` (all matrices, with positions), MagicaVoxel `.xraw`, Ace of Spades `.vxl` maps, `.kvx`, `.binvox`, Minecraft `.schematic` and Sponge `.schem` (block colors from a table) |
| Meshes | `.obj` (with `.mtl` colors and textures, vertex colors) and `.glb` / `.gltf` (node transforms, base color, textures, vertex colors), voxelized at a size you choose, solid or as a shell; y-up or z-up |
| Heightmaps | A PNG or JPEG where brighter is higher: terrain colors by height (sand, grass, forest, rock, snow, with soil underneath), the picture's own colors or grays; optional water level |
| Slice sheets | Every z layer side by side, bottom first, seen from above, as MagicaVoxel's slice export writes them (the layout is found from the 1 px gaps, or a strip of squares; or give a grid), or a folder of one image per layer |
| Pictures | A flat, extruded or relief picture, standing up facing front or lying on the ground |

Models bigger than a part may be (1024 per side) come in as several parts. Agents use `import_file`.

### Reference picture

**Ref** in the strip above the 3D view opens the Reference window: load a picture (or drop one
with Shift held) and it shows on a plane behind the model as seen from the view you choose (front,
back, left, right or top, where it lies under the model), at an opacity you set, sized and placed in
voxels, or over the model instead. It stays put in the world while you switch parts, and is
remembered with the project. Views an agent pinned with `set_reference` can be shown there too, at
their pinned scale. Agents' screenshots leave it out.

### Tools

| Area | Tools |
|---|---|
| Projects | `new_project`, `list_projects`, `open_project`, `save_file` |
| Animation | `set_animation`, `go_to_frame`, `play` (plays it in the window), `set_keyframe`, `delete_keyframe`, `new_drawing`, `remove_drawing`, `frame_strip` (several frames in one image) |
| Rigs | `create_rig` (humanoid, quadruped), `apply_motion` (idle, walk, run, jump, attack, wave, death, quad_walk, quad_idle), `import_animation` (glTF clips) |
| Parts | `list_parts`, `create_part`, `edit_part` (or `"world"`), `transform_part` (move, 90° rotate, flip, free rotation, attach), `set_pivot`, `set_socket`, `modify_part` (rename, duplicate, delete, hide, show, ungroup, detach), `group_parts`, `drop_part` (settle parts onto what's below them), `clean_overlaps` (remove the hidden copies where parts overlap; the model looks the same), `set_layer` (MagicaVoxel layers) |
| Scene | `get_scene_info`, `new_scene`, `open_file`, `import_file` (other voxel formats, meshes, heightmaps, slice sheets, pictures; as parts or a new project), `resize_canvas` |
| Drawing | `set_voxels`, `fill_box`, `draw_shape` (box, ellipsoid, cylinder, cone, pyramid, frustum, torus, capsule, rounded_box, wedge; any `rotation`), `draw_line`, `draw_tube` (curves with tapering radius), `extrude_polygon`, `project_pattern` (a pixel pattern wrapped onto a surface: faces, emblems, carved holes), `set_symmetry` (mirror every edit) |
| Stamps | `save_stamp`, `list_stamps`, `place_stamp`, `delete_stamp` (reusable pieces saved in `<workspace>/stamps`) |
| Surface | `vary_colors` (noise/dither color variation) and `shade_edges` (edge darkening, highlights, cavity AO), both callable by name but not listed to agents since they fight the flat house style; `paint_faces` (snow on top, moss on north faces …), `voxelize_image` |
| Reading | `get_voxels`, `get_slice` (text maps of one or more layers), `get_projection` (color/height map seen along an axis) |
| Safety | `checkpoint` / `restore` (whole-scene snapshots), `set_autosave` (default: every 25 edits) |
| References | `analyze_image` (views, voxel block size, width profiles, dominant colors of a photo or sheet), `set_reference`, `list_references`, `reference_profile` (silhouette as voxel rows), `compare_reference` (IoU, width errors, color agreement, diff image), `paint_from_reference` (project the reference's colors onto the visible voxels) |
| Guidance | `get_guide` (voxel-art craft notes by topic); MCP prompts `build_from_reference`, `build_character`, `build_prop`, `build_environment`, `review_model` (each takes one free-text request) |
| Model tools | `edit_model` (MagicaVoxel's Edit panel: fill, hull, mirror, rotate, …), `transform_model` (scale/shear/rotate/repeat) |
| Shaders | `list_shaders`, `run_shader` (MagicaVoxel voxel shaders, or inline GLSL) |
| Color | `get_palette`, `set_palette_colors`, `load_palette`, `edit_palette` (swap, move, copy, gradient, sort, pack, save, name ramps), `list_palette_presets`, `apply_palette_preset` (PICO-8, DawnBringer, Endesga …), `set_material` (metal, glass, emit, …) |
| Selection | `select`, `move_selection` |
| History | `undo`, `redo` |
| Viewing | `set_camera`, `screenshot` (fast modeler image; `views: "quad"` for front/side/top/3-4 with rulers and gizmo, `highlight_last_edit`), `set_render_settings`, `render` (path traced), `set_view_mode` |
| Export | `export`: **gltf** (`.glb` for game engines), plus MagicaVoxel's formats: obj, ply, mc, cube (meshes), xraw, slab, qb, vox (volumes), iso, 2d, slice (sprite images), point (point cloud) |
| Scripting | `run_script`: a JavaScript program instead of many tool calls (see [Scripting](#scripting)) |

Conventions:
- Coordinates are voxel cells `[x, y, z]`, with z up. Voxel tools work in the edited part's own
  coordinates; pass `part` to any of them to switch parts first. Part positions are world
  coordinates of the part's minimum corner.
- Colors are palette indices 1–255, or `"#rrggbb"`, which picks the nearest palette color.
  Use `set_palette_colors` for exact colors.
- `screenshot` and `render` return PNG images that the agent can see; `screenshot` also returns a short scene summary.
- Edit tools report what changed (added/removed/recolored, bounds), warn when a shape was clipped by
  the canvas, and say when symmetry mirrored the edit.

## Parts and the World view

Like MagicaVoxel's World editor, a scene is a tree of models ("parts") and groups, each with a name,
a hidden flag and a 90° rotation / flip plus a position. `.vox` files keep this tree when opened and
saved, so files from MagicaVoxel round-trip with their objects, groups, names and layers.

- **Tab** switches between editing one part and the **World** view (also the Edit / World switch above
  the 3D view). While editing, the other parts show dimmed for reference, and every brush and Edit
  operation works on the edited part only. Render mode always shows every part.
- In World view, click a part to pick it (Shift adds, Alt picks a part inside a group), drag to move,
  double-click to edit. The World panel on the right lists the tree and has New, Copy, Group,
  Ungroup, Hide, Delete, and rotate / flip / move buttons. MagicaVoxel's World-editor keys work too
  (arrows and PageUp/PageDown move, -/= and 9/0 turn, Ctrl+R group, Ctrl+H hide, Delete).
- Undo steps through voxel edits in the current edit session, then whole-part changes.
- A part's box stays put when you resize or reshape it, so cutting a piece out and fitting it no
  longer shifts it.
- Exports other than `.vox` and glTF flatten all visible parts.
- Voxels are stored sparsely, in 8x8x8 bricks that only take memory once they hold a voxel, so
  empty space is nearly free: a big, mostly empty part, or parts placed thousands of voxels apart,
  cost about what their voxels do. A scene holds up to about a million bricks of voxels (half a
  billion voxels' worth), and the path tracer reaches 16384 voxels along each axis.

### Pivots, free rotation and sockets

These go beyond MagicaVoxel (they are stored in `.vox` attributes MagicaVoxel ignores, so the file
still opens there, just without them):

- **Pivot**: the point a part or group turns about, e.g. an arm's shoulder or a door's hinge. Default:
  the center. Set it in the World panel (Center / Bottom buttons or exact values) or with `set_pivot`.
- **Free rotation**: any angle about the pivot, on top of the exact 90° turns. Shown resampled to the
  voxel grid; the part is edited upright and on its own. MagicaVoxel shows such parts unrotated.
- **Sockets**: named attachment points (hand, muzzle, seat). Shown as green dots on picked parts.
- **Attaching**: a part can be attached to another part, like bones in a skeleton: it then follows
  that part's moves and turns (raise the arm and the sword in its hand comes along). Set it with
  "Attached to" in the World panel (with buttons to snap onto the parent's sockets), or
  `transform_part` with `attach_to: "body:shoulder_r"`, which snaps the part's pivot (or its own
  socket, `attach_socket`) onto that socket and attaches it. The joint becomes the part's pivot.
  In `.vox` files an attached chain is saved as a MagicaVoxel group, so MagicaVoxel shows and moves
  it as one object. Positions are whole voxels, so a socket on a voxel corner and one on a voxel
  center line up to within half a voxel.

## Animation

Click **Anim** in the bottom bar for the timeline: play / pause (`/`), step frames (`,` `.`), frame
count, speed, loop, and smooth (blended) or stepped keys. Frames are numbered from 0.

- **Keyframes**: with more than one frame, moving or turning a part keys it on the current frame
  (the first key off frame 0 also keys frame 0 with where it was). The timeline's **Key** /
  **Remove key** buttons work on the picked part, and its keys show as diamonds. Keys blend about
  the part's pivot, and attached parts follow, so animate from the root down.
- **Flipbook drawings**: **New drawing here** gives the picked part its own copy of its voxels from
  this frame on, to redraw (a blink, a lifted foot). Drawings show as squares.
- Both are saved the way MagicaVoxel stores animation (`nTRN` frames, `nSHP` models with `_f`).
- **Rigs and motions**: World panel ▸ Rig adds a humanoid or four-legged rig of jointed blocks
  (redraw each part as your character). The timeline's motion menu keys a ready-made motion onto
  it: idle, walk, run, jump, attack, wave, death, quad_walk, quad_idle.
- **Importing clips**: **Import...** reads the clips in a `.glb` / `.gltf` file and retargets one onto
  the rig (picked part's rig, or the first one): joints are matched to parts by name (voxely, Mixamo,
  Unreal and Rigify naming), rest poses are lined up so T-pose clips drive arms-down rigs, each part
  turns rigidly like its joint, and the hips carry the clip's movement, scaled to the rig. A good
  free source is Quaternius's [Universal Animation Library](https://quaternius.com/packs/universalanimationlibrary.html)
  (CC0, 45 clips in the free Standard pack; use the Godot `.glb`).
- **glTF export** includes the animation as one clip (sampled every frame; drawings switch by scale).

## Scripting

voxely runs JavaScript (QuickJS, built in). Every MCP tool is a function under `voxely`, renamed to
camelCase with the same arguments: `fill_box` becomes `voxely.fillBox({ from, to, color })`. Tools
return parsed JSON or text, and throw if they fail.

```js
voxely.newProject({ name: "hills", size: [64, 64, 32] });
const grass = voxely.color("#55aa33"), dirt = voxely.color("#7a5230");
const v = voxely.getVolume();          // v.cells is a Uint8Array, x fastest, then y, then z
for (let x = 0; x < 64; x++) for (let y = 0; y < 64; y++) {
  const h = 6 + Math.round(4 * Math.sin(x / 7) * Math.cos(y / 9));
  for (let z = 0; z <= h; z++) v.set(x, y, z, z === h ? grass : dirt);
}
voxely.setVolume(v);
voxely.export({ format: "gltf" });
voxely.saveFile();
```

```sh
voxely script hills.js                 # in the open window (edits show live), else headless
voxely script build.js -- oak 12       # words after -- arrive as the `args` array
voxely script --types > voxely.d.ts    # TypeScript declarations for editor autocomplete
```

- **Bulk edits:** `voxely.getVolume()` / `voxely.setVolume(v)` move a part's whole grid at once, in
  the part's own coordinates. Use them for per-voxel work instead of calling `setVoxels` in a loop.
  `new Volume([x, y, z])` starts an empty grid, and setting it resizes the part.
- **Parts:** like the voxel tools, both take an optional part (`voxely.getVolume({ part: "arm" })`,
  `voxely.setVolume(v, { part: "arm" })`) and default to the part being edited. Build multi-part
  models with `voxely.createPart`, `voxely.transformPart` and `voxely.groupParts`.
- **Undo:** a whole script is one undo step, even across several parts, unless it opens or creates a
  project or calls undo/redo. A script that changes other parts or the tree also folds the edited
  part's earlier unsaved voxel edits into that step.
- **Output:** `console.log` lines and the value of the last expression are returned.
- **Limits:** no file or network access except through voxely's tools; scripts stop after 120 s
  (`--timeout <s>`, or `timeout` on `run_script`).
- **Agents:** the `run_script` MCP tool runs a script in one call (`source` or `path`, plus `args`).
- **Several windows:** the newest window takes the control socket. Set `VOXELY_SOCKET` to a path for
  a window and for the `voxely script` / `voxely mcp` that should drive it, to keep them apart
  (keep the path short: sockets allow about 100 characters).

## glTF export

The Export box's **glTF (.glb)** button (and the `export` tool with `format: "gltf"`) writes one
self-contained `.glb` that Godot, Unity (glTFast), Unreal, Three.js, Babylon and Bevy import directly.
Name the file `.gltf` instead to get readable JSON with the data embedded.

- Mesh: same-color faces merged, 1 voxel = 0.1 m, Y up, centered, front facing +Z.
- Colors: the palette as a 256x1 texture with nearest filtering, so colors stay crisp.
- Materials: one per distinct voxely material, on glTF's metal/roughness model:
  metal maps to metallic/roughness, emit to emissive (`KHR_materials_emissive_strength`),
  glass to `KHR_materials_transmission` + `KHR_materials_ior`.
- Clouds: glTF can't describe volumetric scattering, so cloud materials degrade in layers:
  - Everywhere: alpha blending, with opacity from the cloud's density over its average
    thickness (`1 - e^(-density x 4V/S)`), so clouds read as soft see-through puffs.
  - Where supported: `KHR_materials_diffuse_transmission` and `KHR_materials_volume`
    for light diffusing through and fading with the same density.
  - For engine fog: each cloud color is its own node (`<project>_cloud`) whose `extras` hold
    `"voxely_material": "cloud"`, `palette_index`, `color`, `density` (extinction per voxel,
    1 voxel = 0.1 m), `phase` and `opacity`. Find that node on import and swap in Godot's
    FogVolume, Unity/Unreal volumetric fog, or a custom shader.
- Structure: the scene tree. A root node named after the project, then a node per group and part
  with its transform; attached parts are child nodes of their parent part, ready to animate as a
  rig. Each node's origin is the part's pivot, so rotating it in an engine turns it the same way it
  turns in voxely. Mirrored parts are baked into their meshes, so every node is a plain rotation
  (some engines mishandle mirrored nodes). Sockets are empty child nodes (`extras.voxely_socket: true`) to
  parent weapons, riders or effects to; clouds are child nodes of their part.

Exports pass the Khronos glTF Validator with no errors or warnings (it can't yet check
`KHR_materials_diffuse_transmission`, which is newer than the validator).

## Contributing

Bug reports, ideas and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to
build, test and send changes, and [SECURITY.md](SECURITY.md) for reporting a vulnerability.

## License

voxely is free software under the [GNU General Public License v3.0](LICENSE). Contributions are
accepted under the same license.
