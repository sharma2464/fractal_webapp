# Double Pendulum · Volume Chaos — Agent Brief

## What This Is

An interactive browser-based tool that simulates **1,000,000 double pendulums in parallel on the GPU** and visualises their collective state as a live 3D volumetric object — similar to an MRI scan you can orbit, zoom, and slice.

Each cell in a 1000×1000 grid is a separate double pendulum. The X and Y axes of the grid map to the initial angles θ₁ and θ₂. As time progresses, the state of every pendulum is encoded into a 3D texture (Z = time), producing a solid volume where **chaotic regions appear as dense, bright blobs** and stable regions are semi-transparent.

---

## Repository Layout

```
pendulum/
├── AGENT.md               ← this file
├── TODO.md                ← optimization and feature backlog
├── index.html             ← UI shell (HTML + CSS, no build step)
├── app.js                 ← WebGPU orchestration, render loop, camera, UI
└── shaders.js             ← all WGSL GPU shaders (compute + render)
```

Open `index.html` directly in Chrome 113+ or Edge 113+. No server, no bundler.

---

## Physics

Double pendulum with M = L = 1, g = 9.8. State vector per pendulum: `[θ₁, θ₂, p₁, p₂]` (angles + conjugate momenta).

Equations of motion (Hamiltonian mechanics):

```
δ  = θ₁ − θ₂
D  = 16 − 9·cos²(δ)

dθ₁/dt = (6/D)·(2p₁ − 3·cos(δ)·p₂)
dθ₂/dt = (6/D)·(8p₂ − 3·cos(δ)·p₁)

dp₁/dt = −½·(3g·sin(θ₁) + L·(dθ₁/dt)·(dθ₂/dt)·sin(δ))
dp₂/dt = −½·(g·sin(θ₂)  − L·(dθ₁/dt)·(dθ₂/dt)·sin(δ))
```

Integrated with **4th-order Runge-Kutta (RK4)**, base `dt = 1/60`, variable sub-steps per frame. The UI `Size` number field controls the physical pendulum length scale `L`; larger values slow gravity-driven motion as `g/L`.

GPU implementation: `shaders.js` → `SIMULATE_WGSL`.

---

## GPU Architecture

### Buffers & Textures


| Name       | Type                     | Size                                | Purpose                                              |
| ---------- | ------------------------ | ----------------------------------- | ---------------------------------------------------- |
| `stateBuf` | Storage buffer           | 256² / 512² / 1000² × 16 B          | Current `[θ₁,θ₂,p₁,p₂]` per pendulum                 |
| `dispTex`  | `rgba16float` 2D texture | 128² / 192² / 256²                  | Encoded current frame for 2D display                 |
| `volTex`   | `rgba16float` 3D texture | 128² / 192² / 256² × 64/128/256/512 | Time-history ring buffer or baked Z-parameter volume |


Each voxel in both textures stores `[θ₁_norm, θ₂_norm, p₁_norm, p₂_norm]` in `[0,1]`:

- Angles: `norm = angle/(2π) + 0.5` (wrapped to `[−π, π]` first)
- Momenta: `norm = clamp(p / P_RANGE * 0.5 + 0.5, 0, 1)` where `P_RANGE = 25`

### Compute Pipelines


| Pipeline          | Shader entry     | Workgroup | Per-frame work                                                                                         |
| ----------------- | ---------------- | --------- | ------------------------------------------------------------------------------------------------------ |
| `initPipeline`    | `init_sim`       | 16×16     | On reset/build: write initial `[θ₁,θ₂,p₁,p₂]`, optional time offset, optional Z parameter              |
| `stepPipeline`    | `step_sim`       | 16×16     | Every frame: RK4-advance all active pendulums                                                          |
| `encDispPipeline` | `encode_display` | 16×16     | Every frame: write current state → `dispTex`                                                           |
| `encVolPipeline`  | `encode_volume`  | 16×16     | In Time mode every 2nd frame writes `volTex[currentZ]`; in Build mode writes one swept-parameter slice |


### Render Pipelines


| Pipeline           | Mode      | Description                                                                                 |
| ------------------ | --------- | ------------------------------------------------------------------------------------------- |
| `render2dPipeline` | 2D Live   | Full-screen quad; samples `dispTex`; applies selected Shape formula then hue mapping        |
| `render3dPipeline` | 3D Volume | Full-screen quad; ray-marches `volTex`; applies Shape formula and front-to-back compositing |


### Frame Order (per `requestAnimationFrame`)

```
1. writeBuffer → simParamsBuf, encParamsBuf, cameraBuf, renderParamsBuf
2. compute pass: step_sim        (dispatch ceil(simW/16) × ceil(simH/16))
3. compute pass: encode_display  (dispatch ceil(volW/16) × ceil(volH/16))
4. compute pass: encode_volume   (every 2nd frame in Time mode, same dispatch as above)
5. render pass:  2D or 3D blit/raymarch → canvas
```

---

## Shader Details (`shaders.js`)

### `SIMULATE_WGSL`

Bindings (group 0):

- `@binding(0)` — `storage read_write` — `array<vec4f>` state buffer
- `@binding(1)` — `uniform` — `SimParams` (dt, steps, sim_w, sim_h, th1_center, th2_center, th1_range, th2_range, time_offset_range, z_axis, z_value, pendulum_size)

Entry points:

- `init_sim` — maps grid UV to initial `[θ₁, θ₂, 0, 0]`, applies optional Z parameter, then pre-advances by `fx * time_offset_range`
- `step_sim` — runs `params.steps` RK4 iterations per invocation

### `ENCODE_WGSL`

Bindings (group 0):

- `@binding(0)` — `storage read` — state buffer
- `@binding(1)` — `texture_storage_2d<rgba16float, write>` — dispTex
- `@binding(2)` — `texture_storage_3d<rgba16float, write>` — volTex
- `@binding(3)` — `uniform` — `EncParams` (vol_w, vol_h, z_slice, sim_w, sim_h, p_range)

Entry points:

- `encode_display` — samples state buffer at display resolution → writes dispTex
- `encode_volume`  — samples state buffer at volume resolution → writes volTex at `z_slice`

### `RENDER_2D_WGSL`

Bindings (group 0):

- `@binding(0)` — `texture_2d<f32>` — dispTex
- `@binding(1)` — `sampler`
- `@binding(2)` — `uniform` — `RenderParams` (channel, brightness, hue_offset, hue_freq, formula_mode, noise_fade, render_flags)

Fragment: samples dispTex → evaluates selected Shape formula (`Source`, `Gap`, `Motion`, `Wave`) → `hue2rgb()` → outputs colour.

### `RENDER_3D_WGSL`

Bindings (group 0):

- `@binding(0)` — `uniform` — `Camera` (inv_view_proj mat4, position vec3)
- `@binding(1)` — `uniform` — `RenderParams` (cut_x, cut_y, cut_z, ring_offset, density, brightness, channel, z_mode, opacity_power, opacity_scale, hue_offset, hue_freq, formula_mode, noise_fade, z_scale, render_flags)
- `@binding(2)` — `texture_3d<f32>` — volTex
- `@binding(3)` — `sampler`

Fragment:

1. Reconstructs world-space ray from NDC + inverse view-projection
2. AABB intersection with a box `[−0.5, 0.5] × [−0.5, 0.5] × [−0.5*z_scale, 0.5*z_scale]`
3. Marches 256 steps; at each step:
  - Skips sample if outside cut box (`uvw.x > cut_x` etc.)
  - Remaps Z for ring buffer when `z_mode = 0`; baked parameter volumes use Z directly
  - Reads `volTex` with trilinear filtering
  - Evaluates Shape formula (`Source`, `Gap`, `Motion`, `Wave`)
  - Applies Clean/noise fade gate to reduce weak low-signal samples
  - Transfer function: `opacity = pow(|val − 0.5| × 2, opacity_power) × density × opacity_scale`
  - Front-to-back alpha compositing
4. Adds subtle edge glow only at real cut-plane intersections

---

## Uniform Buffer Layouts

All values little-endian `f32`/`u32`. Must be padded to 16-byte alignment.

### `SimParams` (48 bytes)


| Offset | Type | Field                                    |
| ------ | ---- | ---------------------------------------- |
| 0      | f32  | dt                                       |
| 4      | u32  | steps                                    |
| 8      | u32  | sim_w                                    |
| 12     | u32  | sim_h                                    |
| 16     | f32  | th1_center                               |
| 20     | f32  | th2_center                               |
| 24     | f32  | th1_range                                |
| 28     | f32  | th2_range                                |
| 32     | f32  | time_offset_range                        |
| 36     | u32  | z_axis (0=time, 1=p₁, 2=p₂, 3=θ₁ offset) |
| 40     | f32  | z_value                                  |
| 44     | f32  | pendulum_size                            |


### `EncParams` (48 bytes)


| Offset | Type  | Field   |
| ------ | ----- | ------- |
| 0      | u32   | vol_w   |
| 4      | u32   | vol_h   |
| 8      | u32   | z_slice |
| 12     | u32   | sim_w   |
| 16     | u32   | sim_h   |
| 20–28  | u32×3 | padding |
| 32     | f32   | p_range |
| 36–44  | f32×3 | padding |


### `Camera` (80 bytes)


| Offset | Type           | Field           |
| ------ | -------------- | --------------- |
| 0      | mat4x4f (64 B) | inv_view_proj   |
| 64     | vec3f (12 B)   | camera position |
| 76     | f32            | padding         |


### `RenderParams` (64 bytes, 3D)


| Offset | Type | Field                                                                                           |
| ------ | ---- | ----------------------------------------------------------------------------------------------- |
| 0      | f32  | cut_x                                                                                           |
| 4      | f32  | cut_y                                                                                           |
| 8      | f32  | cut_z                                                                                           |
| 12     | f32  | ring_offset (= currentZ / VOL_D)                                                                |
| 16     | f32  | density                                                                                         |
| 20     | f32  | brightness                                                                                      |
| 24     | u32  | channel (0=θ₁ 1=θ₂ 2=p₁ 3=p₂)                                                                   |
| 28     | u32  | z_mode (0=time, 1=param_sweep)                                                                  |
| 32     | f32  | opacity_power                                                                                   |
| 36     | f32  | opacity_scale                                                                                   |
| 40     | f32  | hue_offset                                                                                      |
| 44     | f32  | hue_freq                                                                                        |
| 48     | u32  | formula_mode (0=Source, 1=Gap, 2=Motion, 3=Wave)                                                |
| 52     | f32  | noise_fade                                                                                      |
| 56     | f32  | z_scale                                                                                         |
| 60     | u32  | render_flags (bit 0=B/W alpha, bit 1=invert Clean, bit 2=invert Contrast, bit 3=invert Opacity) |


### `RenderParams` (32 bytes, 2D)


| Offset | Type | Field                                                                                           |
| ------ | ---- | ----------------------------------------------------------------------------------------------- |
| 0      | u32  | channel (0=θ₁ 1=θ₂ 2=p₁ 3=p₂)                                                                   |
| 4      | f32  | brightness                                                                                      |
| 8      | f32  | hue_offset                                                                                      |
| 12     | f32  | hue_freq                                                                                        |
| 16     | u32  | formula_mode (0=Source, 1=Gap, 2=Motion, 3=Wave)                                                |
| 20     | f32  | noise_fade                                                                                      |
| 24     | u32  | render_flags (bit 0=B/W alpha, bit 1=invert Clean, bit 2=invert Contrast, bit 3=invert Opacity) |
| 28     | u32  | padding                                                                                         |


---

## Camera (`OrbitCamera` in `app.js`)

Spherical-coordinate orbit camera:

- `azimuth`, `elevation`, `radius` → Cartesian `position()`
- `invViewProj()` = `inverse(perspective × lookAt)`
- Mouse drag → update azimuth/elevation
- Shift-drag or right-drag → pan camera target
- Scroll wheel → update radius

Pure JS mat4: `mat4Perspective`, `mat4LookAt`, `mat4Mul`, `mat4Inv` — all implemented inline in `app.js` (no external library).

---

## What Is Already Working

- WebGPU init with error message for unsupported browsers
- 1000×1000 pendulum simulation on GPU (RK4)
- Initial condition grid: X = θ₁ range, Y = θ₂ range
- 2D live view with channel selection, brightness, hue shift, Hue/B-W-alpha palette, Shape formula selection, Clean/noise fade, and invert toggles
- 3D volume ring-buffer with configurable Z depth (64/128/256/512 slices)
- Baked Z-parameter volume mode for p₁, p₂, and θ₁ offset
- Ray-march renderer with front-to-back compositing
- Cross-section cut sliders (X, Y, Z)
- Orbit camera (mouse + touch), wheel zoom, and shift/right-drag panning
- UI: modern compact collapsible left sidebar with generic labels, technical hover tooltips, and mode-specific control visibility
- UI controls: speed down to 0.01×, live X/Y range reset, delay/time offset, physical pendulum Size, density, brightness, channel, Clean/noise fade, invert Clean/Contrast/Opacity, reset, pause, PNG export
- 3D physical box depth stretch via `Depth size` / `z_scale`
- Quality controls: simulation resolution (256²/512²/1000²), volume XY resolution (128²/192²/256²), Z depth

---

## What Needs Completion / Known Issues

### 1. Chaos metric overlay (not yet implemented)

The MRI-like segmentation of chaotic vs stable regions currently relies on the selectable Shape formula plus opacity transfer function. A proper chaos metric would be:

**Option A — Lyapunov divergence (GPU):**

- Maintain a second state buffer `stateBuf_perturbed` with each pendulum offset by `ε = 1e-6`
- Each frame, compute `log(|state − state_perturbed| / ε)` → store as the A-channel of the volume
- Use this as the opacity source instead of raw state value

**Option B — Flip time:**

- Detect when `|θ₁| > π` (pendulum has gone over the top) for the first time
- Store the flip time as a normalised value — cells that flip early are highly chaotic

Option B is simpler to implement and more visually striking.

### 2. Transfer function editor (not yet implemented)

Currently the transfer function is slider-controlled (`opacity_power`, `opacity_scale`, `hue_offset`, `hue_freq`, `noise_fade`) but still procedural. A proper volume renderer has a **1D transfer function texture** (256 entries, each `[R, G, B, A]`) that maps a scalar value to colour+opacity.

Implementation:

- Add a `tf_tex : texture_1d<f32>` binding to the 3D render shader
- Replace the inline `hue2rgb` + opacity calculation with `textureSample(tf_tex, tf_smp, val)`
- Build a small canvas-based TF editor in the UI (drag control points for colour and opacity)

### 3. Robustness / UX polish

- Building a baked Z volume pauses live simulation; switching back to Time resumes live history. Keep watching for confusing state transitions between Build mode and Time mode.
- Very high `Delay`/time-offset values at 1000² simulation can be expensive because init may pre-advance many RK4 steps per cell.

---

## How to Add a Feature (step-by-step pattern)

1. **Add the uniform field** to the relevant WGSL struct in `shaders.js`
2. **Update the `_upload*Params()` method** in `app.js` to write the new value into the `ArrayBuffer` at the correct byte offset
3. **Add the UI control** in `index.html` and wire it to `this.params.newField` in `_setupUI()`
4. **If adding a new texture or buffer**: create it in `_createBuffers()` / `_createTextures()`, then rebuild the affected bind group in `_createBindGroups()`
5. **If adding a new pipeline**: create the `GPUComputePipeline` or `GPURenderPipeline` in `_createPipelines()`, create its bind group, dispatch/draw it in `_loop()`

---

## Browser Requirements


| Browser | Min version   | Notes                                                |
| ------- | ------------- | ---------------------------------------------------- |
| Chrome  | 113           | WebGPU enabled by default                            |
| Edge    | 113           | WebGPU enabled by default                            |
| Firefox | —             | WebGPU behind flag (`dom.webgpu.enabled`) as of 2024 |
| Safari  | 18 (macOS 15) | Partial support                                      |


The app shows a visible error message if `navigator.gpu` is absent.

---

## Running Locally

```bash
# Just open the file — scripts are classic <script> tags, no module server required
open index.html          # macOS
start index.html         # Windows
xdg-open index.html      # Linux
```

> **Note:** If a browser still blocks local assets from `file://`, serve locally:
>
> ```bash
> python3 -m http.server 8080
> # then open http://localhost:8080
> ```

