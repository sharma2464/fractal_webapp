// ─── WGSL Shaders ─────────────────────────────────────────────────────────────

// ------------------------------------------------------------
// 1. Simulation compute shader
//    Entry points: init_sim, step_sim
// ------------------------------------------------------------
const SIMULATE_WGSL = /* wgsl */`
struct SimParams {
  dt         : f32,
  steps      : u32,
  sim_w      : u32,
  sim_h      : u32,
  th1_center : f32,
  th2_center : f32,
  th1_range  : f32,
  th2_range  : f32,
  time_offset_range : f32,
  z_axis     : u32,
  z_value    : f32,
  pendulum_size : f32,
  system_mode : u32,
  random_seed : f32,
  random_amount : f32,
  symmetry_break : f32,
  damping : f32,
  drive : f32,
  field_strength : f32,
  _p0 : u32,
}

@group(0) @binding(0) var<storage, read_write> states : array<vec4f>;
@group(0) @binding(1) var<uniform>             params : SimParams;

fn hash21(p : vec2f) -> f32 {
  let h = dot(p, vec2f(127.1, 311.7)) + params.random_seed * 19.19;
  return fract(sin(h) * 43758.5453123);
}

// Double pendulum derivatives. pendulum_size scales gravity as g/L.
fn deriv(s : vec4f) -> vec4f {
  let g   = 9.8 / max(params.pendulum_size, 0.01);
  let d   = s.x - s.y;
  let cd  = cos(d);
  let sd  = sin(d);
  let den = 16.0 - 9.0 * cd * cd;
  let c   = 6.0 / den;
  let w1  = c * (2.0*s.z - 3.0*cd*s.w);
  let w2  = c * (8.0*s.w - 3.0*cd*s.z);
  let eb  = w1 * w2 * sd;
  var out = vec4f(
    w1,
    w2,
    -0.5 * (3.0 * g * sin(s.x) + eb),
    -0.5 * (      g * sin(s.y) - eb)
  );
  if params.system_mode == 1u {
    out.z += params.drive * sin(s.y * 2.0 + s.x);
    out.w += params.drive * cos(s.x * 2.0 - s.y);
  } else if params.system_mode == 2u {
    out.z -= params.damping * s.z;
    out.w -= params.damping * s.w;
  } else if params.system_mode == 3u {
    let attract = vec2f(sin(s.y * 1.7), cos(s.x * 1.3));
    out.z += params.field_strength * attract.x - params.damping * s.z;
    out.w += params.field_strength * attract.y - params.damping * s.w;
  } else if params.system_mode == 4u {
    let layer = sin((s.x + s.y) * 3.0 + (s.z - s.w) * 2.0);
    out.z += params.drive * layer + params.field_strength * sin(s.y * 5.0);
    out.w -= params.drive * layer - params.field_strength * cos(s.x * 5.0);
  }
  return out;
}

fn rk4(s : vec4f, dt : f32) -> vec4f {
  let k1 = deriv(s);
  let k2 = deriv(s + 0.5*dt*k1);
  let k3 = deriv(s + 0.5*dt*k2);
  let k4 = deriv(s + dt*k3);
  return s + (dt / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4);
}

@compute @workgroup_size(16, 16)
fn step_sim(@builtin(global_invocation_id) gid : vec3u) {
  if gid.x >= params.sim_w || gid.y >= params.sim_h { return; }
  let idx = gid.y * params.sim_w + gid.x;
  var s = states[idx];
  for (var i = 0u; i < params.steps; i++) {
    s = rk4(s, params.dt);
  }
  states[idx] = s;
}

@compute @workgroup_size(16, 16)
fn init_sim(@builtin(global_invocation_id) gid : vec3u) {
  if gid.x >= params.sim_w || gid.y >= params.sim_h { return; }
  let fx = f32(gid.x) / f32(params.sim_w - 1u);
  let fy = f32(gid.y) / f32(params.sim_h - 1u);
  var s = vec4f(
    params.th1_center + (fx - 0.5) * params.th1_range,
    params.th2_center + (fy - 0.5) * params.th2_range,
    0.0,
    0.0
  );
  let jitter = (vec4f(
    hash21(vec2f(fx, fy)),
    hash21(vec2f(fy + 3.1, fx + 1.7)),
    hash21(vec2f(fx + 9.2, fy + 4.4)),
    hash21(vec2f(fy + 8.8, fx + 2.6))
  ) - vec4f(0.5)) * params.random_amount;
  s.x += jitter.x * 6.2831853;
  s.y += jitter.y * 6.2831853;
  s.z += jitter.z * 4.0;
  s.w += jitter.w * 4.0;
  let sym = (fx - 0.5) * (fy - 0.5);
  s.x += params.symmetry_break * sym * 6.2831853;
  s.y -= params.symmetry_break * sym * 6.2831853;
  switch params.z_axis {
    case 1u: { s.z = params.z_value; }
    case 2u: { s.w = params.z_value; }
    case 3u: { s.x += params.z_value; }
    default: {}
  }

  let offset_steps = min(u32(max(0.0, floor((fx * params.time_offset_range) / params.dt + 0.5))), 1000u);
  for (var i = 0u; i < offset_steps; i++) {
    s = rk4(s, params.dt);
  }
  states[gid.y * params.sim_w + gid.x] = s;
}
`;

// ------------------------------------------------------------
// 2. Encode compute shader
//    Entry points: encode_display (→ 2D tex), encode_volume (→ 3D slice)
// ------------------------------------------------------------
const ENCODE_WGSL = /* wgsl */`
struct EncParams {
  vol_w   : u32,
  vol_h   : u32,
  z_slice : u32,
  sim_w   : u32,
  sim_h   : u32,
  analysis_mode : u32,
  frame_count   : u32,
  _p2     : u32,
  p_range : f32,
  _f0     : f32,
  _f1     : f32,
  _f2     : f32,
}

@group(0) @binding(0) var<storage, read>  states  : array<vec4f>;
@group(0) @binding(1) var                 disp    : texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var                 vol     : texture_storage_3d<rgba16float, write>;
@group(0) @binding(3) var<uniform>        params  : EncParams;
@group(0) @binding(4) var<storage, read_write> analysis : array<f32>;

// Wrap angle to [-PI, PI] then normalise to [0, 1]
fn norm_angle(a : f32) -> f32 {
  let PI2 = 6.28318530718;
  let PI  = 3.14159265359;
  var v   = a - PI2 * floor((a + PI) / PI2);
  return v / PI2 + 0.5;
}

fn norm_momentum(p : f32) -> f32 {
  return clamp(p / params.p_range * 0.5 + 0.5, 0.0, 1.0);
}

fn encode_state(s : vec4f) -> vec4f {
  return vec4f(
    norm_angle(s.x),
    norm_angle(s.y),
    norm_momentum(s.z),
    norm_momentum(s.w)
  );
}

fn sim_index_at(vx : u32, vy : u32, vw : u32, vh : u32) -> u32 {
  let sx = u32(f32(vx) / f32(vw) * f32(params.sim_w));
  let sy = u32(f32(vy) / f32(vh) * f32(params.sim_h));
  return min(sy, params.sim_h - 1u) * params.sim_w + min(sx, params.sim_w - 1u);
}

fn sim_at_vol(vx : u32, vy : u32) -> vec4f {
  return states[sim_index_at(vx, vy, params.vol_w, params.vol_h)];
}

fn phase_distance(a : vec4f, b : vec4f) -> f32 {
  let da = abs(encode_state(a) - encode_state(b));
  return length(da);
}

fn lyapunov_proxy(vx : u32, vy : u32) -> f32 {
  let idx = sim_index_at(vx, vy, params.vol_w, params.vol_h);
  let x1 = min(idx + 1u, (idx / params.sim_w) * params.sim_w + params.sim_w - 1u);
  let y1 = min(idx + params.sim_w, params.sim_w * params.sim_h - 1u);
  let d = 0.5 * (phase_distance(states[idx], states[x1]) + phase_distance(states[idx], states[y1]));
  return clamp(log2(1.0 + d * 32.0) / 5.0, 0.0, 1.0);
}

fn flip_time(idx : u32, s : vec4f) -> f32 {
  let flipped = max(abs(s.x), abs(s.y)) >= 3.14159265359;
  var first = analysis[idx];
  if flipped && first <= 0.0 {
    first = max(0.001, clamp(f32(params.frame_count) / 4096.0, 0.0, 1.0));
    analysis[idx] = first;
  }
  return first;
}

fn encode_metric(vx : u32, vy : u32, vw : u32, vh : u32) -> vec4f {
  let idx = sim_index_at(vx, vy, vw, vh);
  let s = states[idx];
  if params.analysis_mode == 1u {
    let v = flip_time(idx, s);
    return vec4f(v, v, v, 1.0);
  }
  if params.analysis_mode == 2u {
    let v = lyapunov_proxy(vx, vy);
    return vec4f(v, v, v, 1.0);
  }
  return encode_state(s);
}

@compute @workgroup_size(16, 16)
fn encode_display(@builtin(global_invocation_id) gid : vec3u) {
  let dim = textureDimensions(disp);
  if gid.x >= dim.x || gid.y >= dim.y { return; }
  textureStore(disp, vec2u(gid.x, gid.y), encode_metric(gid.x, gid.y, dim.x, dim.y));
}

@compute @workgroup_size(16, 16)
fn encode_volume(@builtin(global_invocation_id) gid : vec3u) {
  if gid.x >= params.vol_w || gid.y >= params.vol_h { return; }
  textureStore(vol, vec3u(gid.x, gid.y, params.z_slice), encode_metric(gid.x, gid.y, params.vol_w, params.vol_h));
}
`;

// ------------------------------------------------------------
// 3. Render shaders
//    2D mode: blit display texture
//    3D mode: ray march through volume
// ------------------------------------------------------------
const RENDER_2D_WGSL = /* wgsl */`
struct RenderParams {
  channel    : u32,
  brightness : f32,
  hue_offset : f32,
  hue_freq   : f32,
  formula_mode : u32,
  noise_fade   : f32,
  render_flags  : u32,
  analysis_mode : u32,
  opacity_power : f32,
  opacity_scale : f32,
  formula_mode_b : u32,
  warp_mode      : u32,
  formula_mix    : f32,
  iso_threshold  : f32,
  iso_width      : f32,
  _f0            : f32,
  _p0            : u32,
  _p1            : u32,
}

@group(0) @binding(0) var disp_tex : texture_2d<f32>;
@group(0) @binding(1) var disp_smp : sampler;
@group(0) @binding(2) var<uniform> rp : RenderParams;
@group(0) @binding(3) var tf_tex : texture_2d<f32>;
@group(0) @binding(4) var tf_smp : sampler;

struct VSOut {
  @builtin(position) pos : vec4f,
  @location(0)       uv  : vec2f,
}

fn hue2rgb(h : f32) -> vec3f {
  let r = abs(h * 6.0 - 3.0) - 1.0;
  let g = 2.0 - abs(h * 6.0 - 2.0);
  let b = 2.0 - abs(h * 6.0 - 4.0);
  return saturate(vec3f(r, g, b));
}

fn source_value(s : vec4f) -> f32 {
  if rp.analysis_mode != 0u {
    return s.r;
  }
  switch rp.channel {
    case 0u  : { return s.r; }
    case 1u  : { return s.g; }
    case 2u  : { return s.b; }
    default  : { return s.a; }
  }
}

fn energy_value(s : vec4f) -> f32 {
  let angles = length(s.rg - vec2f(0.5));
  let motion = length(s.ba - vec2f(0.5));
  return clamp(angles * 1.2 + motion * 1.6, 0.0, 1.0);
}

fn formula_by_mode(mode : u32, s : vec4f, uv : vec2f) -> f32 {
  let c = uv - vec2f(0.5);
  switch mode {
    case 1u: {
      return abs(s.r - s.g);
    }
    case 2u: {
      return clamp(length(s.ba - vec2f(0.5)) * 1.41421356, 0.0, 1.0);
    }
    case 3u: {
      let phase = (s.r - s.g + uv.x - uv.y) * 18.8495559 + (s.b - s.a) * 6.2831853;
      return 0.5 + 0.5 * sin(phase);
    }
    case 4u: {
      return energy_value(s);
    }
    case 5u: {
      let curl = (s.b - 0.5) * (uv.y - 0.5) - (s.a - 0.5) * (uv.x - 0.5);
      return clamp(abs(curl) * 5.0, 0.0, 1.0);
    }
    case 6u: {
      let phase = dot(s, vec4f(7.0, -11.0, 13.0, -17.0)) + length(c) * 18.0;
      return 0.5 + 0.5 * sin(phase * 3.14159265);
    }
    case 7u: {
      let d1 = length(s.rg - vec2f(0.25, 0.75));
      let d2 = length(s.ba - vec2f(0.7, 0.3));
      return 1.0 - smoothstep(0.02, 0.42, min(d1, d2));
    }
    case 8u: {
      let folded = abs(fract((uv + s.rg * 0.35) * 4.0) - 0.5) * 2.0;
      return 1.0 - min(folded.x, folded.y);
    }
    case 9u: {
      let v = source_value(s);
      return 1.0 - smoothstep(0.0, 0.04, abs(fract(v * 12.0) - 0.5));
    }
    case 10u: {
      return clamp(abs(s.r - s.g) * 0.7 + length(s.ba - vec2f(0.5)) * 1.1, 0.0, 1.0);
    }
    default: {
      return source_value(s);
    }
  }
}

fn formula_value(s : vec4f, uv : vec2f) -> f32 {
  let a = formula_by_mode(rp.formula_mode, s, uv);
  let b = formula_by_mode(rp.formula_mode_b, s, uv);
  return mix(a, b, rp.formula_mix);
}

fn warp_uv(uv : vec2f, s : vec4f) -> vec2f {
  let c = uv - vec2f(0.5);
  switch rp.warp_mode {
    case 1u: {
      let r = length(c);
      let a = atan2(c.y, c.x);
      return fract(vec2f(a / 6.2831853 + 0.5, r * 1.65));
    }
    case 2u: {
      let r = length(c);
      let a = atan2(c.y, c.x) + r * 7.0;
      return clamp(vec2f(cos(a), sin(a)) * r + vec2f(0.5), vec2f(0.0), vec2f(1.0));
    }
    case 3u: {
      let a = (s.r - s.g) * 3.14159265 + length(c) * 4.0;
      let cs = cos(a);
      let sn = sin(a);
      return clamp(vec2f(c.x * cs - c.y * sn, c.x * sn + c.y * cs) + vec2f(0.5), vec2f(0.0), vec2f(1.0));
    }
    case 4u: {
      let offset = (s.ba - vec2f(0.5)) * 0.28 + vec2f(sin(s.r * 12.0), cos(s.g * 12.0)) * 0.035;
      return fract(uv + offset);
    }
    default: {
      return uv;
    }
  }
}

fn iso_shape(val : f32) -> f32 {
  if rp.iso_width <= 0.001 {
    return val;
  }
  return 1.0 - smoothstep(0.0, rp.iso_width, abs(val - rp.iso_threshold));
}

fn isolate_signal(s : vec4f, val : f32) -> f32 {
  switch rp.formula_mode {
    case 1u: { return val; }
    case 2u: { return val; }
    case 3u: { return abs(val - 0.5) * 2.0; }
    default: { return abs(source_value(s) - 0.5) * 2.0; }
  }
}

fn clean_gate(s : vec4f, val : f32) -> f32 {
  let signal = isolate_signal(s, val);
  var gate = smoothstep(0.18, 0.75, signal);
  if (rp.render_flags & 2u) != 0u {
    gate = 1.0 - gate;
  }
  return mix(1.0, gate, rp.noise_fade);
}

fn contrast_signal(val : f32) -> f32 {
  var deviation = abs(val - 0.5) * 2.0;
  if (rp.render_flags & 4u) != 0u {
    deviation = 1.0 - deviation;
  }
  return clamp(deviation, 0.0, 1.0);
}

@vertex
fn vs_main(@builtin(vertex_index) vi : u32) -> VSOut {
  var corners = array<vec2f, 4>(vec2f(-1,-1), vec2f(1,-1), vec2f(-1,1), vec2f(1,1));
  var idx     = array<u32,  6>(0u,1u,2u, 2u,1u,3u);
  let c = corners[idx[vi]];
  return VSOut(vec4f(c, 0.0, 1.0), c * 0.5 + 0.5);
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4f {
  let base_uv = vec2f(in.uv.x, 1.0 - in.uv.y);
  let base_s  = textureSampleLevel(disp_tex, disp_smp, base_uv, 0.0);
  let uv = warp_uv(base_uv, base_s);
  let s  = textureSampleLevel(disp_tex, disp_smp, uv, 0.0);
  let raw_val = formula_value(s, uv);
  let val = iso_shape(raw_val);
  let tf = textureSampleLevel(tf_tex, tf_smp, vec2f(clamp(val, 0.0, 1.0), 0.5), 0.0);
  let hue = fract(val * rp.hue_freq + rp.hue_offset);
  let gate = clean_gate(s, val);
  var rgb = hue2rgb(hue) * rp.brightness;
  if (rp.render_flags & 16u) != 0u {
    return vec4f(mix(vec3f(0.04, 0.04, 0.08), tf.rgb * rp.brightness, tf.a * gate), 1.0);
  }
  if (rp.render_flags & 1u) != 0u {
    var intensity = contrast_signal(val) * gate;
    if (rp.render_flags & 8u) != 0u {
      intensity = 1.0 - intensity;
    }
    rgb = vec3f(clamp(intensity * rp.brightness, 0.0, 1.0));
    return vec4f(rgb, 1.0);
  }
  if (rp.render_flags & 8u) != 0u {
    return vec4f(mix(rgb, vec3f(0.04, 0.04, 0.08), gate), 1.0);
  }
  return vec4f(mix(vec3f(0.04, 0.04, 0.08), rgb, gate), 1.0);
}
`;

const RENDER_3D_WGSL = /* wgsl */`
struct Camera {
  inv_vp   : mat4x4<f32>,
  position : vec3f,
  _pad     : f32,
}

struct RenderParams {
  cut_x      : f32,
  cut_y      : f32,
  cut_z      : f32,
  ring_offset: f32,   // current_z / VOL_D, for ring-buffer Z remapping
  density    : f32,
  brightness : f32,
  channel    : u32,   // 0=theta1 1=theta2 2=p1 3=p2
  z_mode     : u32,   // 0=time ring buffer, 1=baked parameter sweep
  opacity_power : f32,
  opacity_scale : f32,
  hue_offset    : f32,
  hue_freq      : f32,
  formula_mode  : u32,
  noise_fade    : f32,
  z_scale       : f32,
  render_flags  : u32,
  analysis_mode : u32,
  slice_axis    : u32,
  formula_mode_b : u32,
  warp_mode      : u32,
  formula_mix    : f32,
  iso_threshold  : f32,
  iso_width      : f32,
  _f0            : f32,
  _p0            : u32,
  _p1            : u32,
}

@group(0) @binding(0) var<uniform> cam     : Camera;
@group(0) @binding(1) var<uniform> rp      : RenderParams;
@group(0) @binding(2) var          vol_tex : texture_3d<f32>;
@group(0) @binding(3) var          vol_smp : sampler;
@group(0) @binding(4) var          tf_tex  : texture_2d<f32>;
@group(0) @binding(5) var          tf_smp  : sampler;

struct VSOut {
  @builtin(position) pos : vec4f,
  @location(0)       ndc : vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vi : u32) -> VSOut {
  var corners = array<vec2f, 4>(vec2f(-1,-1), vec2f(1,-1), vec2f(-1,1), vec2f(1,1));
  var idx     = array<u32,  6>(0u,1u,2u, 2u,1u,3u);
  let c = corners[idx[vi]];
  return VSOut(vec4f(c, 0.0, 1.0), c);
}

fn hue2rgb(h : f32) -> vec3f {
  let r = abs(h * 6.0 - 3.0) - 1.0;
  let g = 2.0 - abs(h * 6.0 - 2.0);
  let b = 2.0 - abs(h * 6.0 - 4.0);
  return saturate(vec3f(r, g, b));
}

// AABB intersection for unit cube centered at origin
fn ray_aabb(ro : vec3f, rd : vec3f) -> vec2f {
  let half_box = vec3f(0.5, 0.5, 0.5 * max(rp.z_scale, 0.01));
  let inv  = 1.0 / rd;
  let t0   = (-half_box - ro) * inv;
  let t1   = ( half_box - ro) * inv;
  let tmin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
  let tmax = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  return vec2f(tmin, tmax);
}

fn inside_cut_box(uvw : vec3f) -> bool {
  return all(uvw >= vec3f(0.0)) &&
         uvw.x <= rp.cut_x &&
         uvw.y <= rp.cut_y &&
         uvw.z <= rp.cut_z;
}

fn cut_plane_hit_glow(ro_uvw : vec3f, rd_uvw : vec3f, axis : u32, cut : f32, t_start : f32, t_end : f32) -> f32 {
  if cut >= 0.999 { return 0.0; }
  var denom = rd_uvw.x;
  if axis == 1u { denom = rd_uvw.y; }
  if axis == 2u { denom = rd_uvw.z; }
  if abs(denom) < 0.0001 { return 0.0; }

  let t = (cut - ro_uvw[axis]) / denom;
  if t < t_start || t > t_end { return 0.0; }

  let hit = ro_uvw + rd_uvw * t;
  if !inside_cut_box(hit) { return 0.0; }
  if axis == rp.slice_axis {
    return 0.34;
  }
  return 0.2;
}

fn source_value(s : vec4f) -> f32 {
  if rp.analysis_mode != 0u {
    return s.r;
  }
  switch rp.channel {
    case 0u  : { return s.r; }
    case 1u  : { return s.g; }
    case 2u  : { return s.b; }
    default  : { return s.a; }
  }
}

fn energy_value(s : vec4f) -> f32 {
  let angles = length(s.rg - vec2f(0.5));
  let motion = length(s.ba - vec2f(0.5));
  return clamp(angles * 1.2 + motion * 1.6, 0.0, 1.0);
}

fn formula_by_mode(mode : u32, s : vec4f, uvw : vec3f) -> f32 {
  let c = uvw - vec3f(0.5);
  switch mode {
    case 1u: {
      return abs(s.r - s.g);
    }
    case 2u: {
      return clamp(length(s.ba - vec2f(0.5)) * 1.41421356, 0.0, 1.0);
    }
    case 3u: {
      let phase = (s.r - s.g + uvw.x - uvw.y + uvw.z) * 18.8495559 + (s.b - s.a) * 6.2831853;
      return 0.5 + 0.5 * sin(phase);
    }
    case 4u: {
      return energy_value(s);
    }
    case 5u: {
      let curl = (s.b - 0.5) * c.y - (s.a - 0.5) * c.x + (s.r - s.g) * c.z;
      return clamp(abs(curl) * 4.0, 0.0, 1.0);
    }
    case 6u: {
      let phase = dot(s, vec4f(7.0, -11.0, 13.0, -17.0)) + length(c) * 18.0 + uvw.z * 9.0;
      return 0.5 + 0.5 * sin(phase * 3.14159265);
    }
    case 7u: {
      let d1 = length(s.rg - vec2f(0.25, 0.75));
      let d2 = length(s.ba - vec2f(0.7, 0.3));
      return 1.0 - smoothstep(0.02, 0.42, min(d1, d2));
    }
    case 8u: {
      let folded = abs(fract((uvw + vec3f(s.r, s.g, s.b) * 0.35) * 4.0) - 0.5) * 2.0;
      return 1.0 - min(min(folded.x, folded.y), folded.z);
    }
    case 9u: {
      let v = source_value(s);
      return 1.0 - smoothstep(0.0, 0.04, abs(fract(v * 12.0 + uvw.z * 2.0) - 0.5));
    }
    case 10u: {
      return clamp(abs(s.r - s.g) * 0.7 + length(s.ba - vec2f(0.5)) * 1.1, 0.0, 1.0);
    }
    default: {
      return source_value(s);
    }
  }
}

fn formula_value(s : vec4f, uvw : vec3f) -> f32 {
  let a = formula_by_mode(rp.formula_mode, s, uvw);
  let b = formula_by_mode(rp.formula_mode_b, s, uvw);
  return mix(a, b, rp.formula_mix);
}

fn warp_coords(uvw : vec3f, s : vec4f) -> vec3f {
  let c = uvw - vec3f(0.5);
  switch rp.warp_mode {
    case 1u: {
      let r = length(c.xy);
      let a = atan2(c.y, c.x);
      return vec3f(fract(a / 6.2831853 + 0.5), clamp(r * 1.65, 0.0, 1.0), uvw.z);
    }
    case 2u: {
      let r = length(c.xy);
      let a = atan2(c.y, c.x) + r * 7.0 + c.z * 3.0;
      return clamp(vec3f(cos(a) * r + 0.5, sin(a) * r + 0.5, uvw.z), vec3f(0.0), vec3f(1.0));
    }
    case 3u: {
      let a = (s.r - s.g) * 3.14159265 + length(c) * 4.0;
      let cs = cos(a);
      let sn = sin(a);
      return clamp(vec3f(c.x * cs - c.y * sn, c.x * sn + c.y * cs, uvw.z + (s.b - 0.5) * 0.12), vec3f(-0.5), vec3f(0.5)) + vec3f(0.5);
    }
    case 4u: {
      let offset = vec3f(s.b - 0.5, s.a - 0.5, s.r - s.g) * 0.22;
      return fract(uvw + offset);
    }
    default: {
      return uvw;
    }
  }
}

fn iso_shape(val : f32) -> f32 {
  if rp.iso_width <= 0.001 {
    return val;
  }
  return 1.0 - smoothstep(0.0, rp.iso_width, abs(val - rp.iso_threshold));
}

fn isolate_signal(s : vec4f, val : f32) -> f32 {
  switch rp.formula_mode {
    case 1u: { return val; }
    case 2u: { return val; }
    case 3u: { return abs(val - 0.5) * 2.0; }
    default: { return abs(source_value(s) - 0.5) * 2.0; }
  }
}

fn clean_gate(s : vec4f, val : f32) -> f32 {
  let signal = isolate_signal(s, val);
  var gate = smoothstep(0.18, 0.75, signal);
  if (rp.render_flags & 2u) != 0u {
    gate = 1.0 - gate;
  }
  return mix(1.0, gate, rp.noise_fade);
}

fn contrast_signal(val : f32) -> f32 {
  var deviation = abs(val - 0.5) * 2.0;
  if (rp.render_flags & 4u) != 0u {
    deviation = 1.0 - deviation;
  }
  return clamp(deviation, 0.0, 1.0);
}

fn volume_color(uvw : vec3f) -> vec4f {
  // Remap only live time history; baked parameter sweeps use Z directly.
  var z_r = uvw.z;
  if rp.z_mode == 0u {
    z_r = fract(uvw.z + rp.ring_offset + 1.0);
  }
  let uvw_r = vec3f(uvw.x, uvw.y, z_r);
  let base_s = textureSampleLevel(vol_tex, vol_smp, uvw_r, 0.0);
  let warped = warp_coords(uvw, base_s);
  var wz = warped.z;
  if rp.z_mode == 0u {
    wz = fract(warped.z + rp.ring_offset + 1.0);
  }
  let s     = textureSampleLevel(vol_tex, vol_smp, vec3f(warped.x, warped.y, wz), 0.0);
  let raw_val = formula_value(s, warped);
  let val   = iso_shape(raw_val);
  let tf    = textureSampleLevel(tf_tex, tf_smp, vec2f(clamp(val, 0.0, 1.0), 0.5), 0.0);

  let hue       = fract(val * rp.hue_freq + rp.hue_offset);
  var color     = hue2rgb(hue);
  if (rp.render_flags & 1u) != 0u {
    color = vec3f(1.0);
  }
  let contrast  = pow(contrast_signal(val), rp.opacity_power);
  var alpha     = contrast * rp.density * rp.opacity_scale * clean_gate(s, val);
  if (rp.render_flags & 8u) != 0u {
    alpha = 1.0 - clamp(alpha, 0.0, 1.0);
  }
  alpha = clamp(alpha, 0.0, 1.0);
  if (rp.render_flags & 16u) != 0u {
    color = tf.rgb;
    alpha = clamp(alpha * tf.a * 2.0, 0.0, 1.0);
  }
  return vec4f(color * rp.brightness, alpha);
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4f {
  // Reconstruct world-space ray
  let near4 = cam.inv_vp * vec4f(in.ndc, -1.0, 1.0);
  let far4  = cam.inv_vp * vec4f(in.ndc,  1.0, 1.0);
  let p0    = near4.xyz / near4.w;
  let p1    = far4.xyz  / far4.w;
  let rd    = normalize(p1 - p0);
  let ro    = cam.position;

  let tr = ray_aabb(ro, rd);
  if tr.x > tr.y { return vec4f(0.04, 0.04, 0.08, 1.0); }

  let t_start = max(tr.x, 0.0);
  let t_end   = tr.y;
  let ray_len = t_end - t_start;
  var samples_per_unit = 192.0;
  var min_samples = 72.0;
  var max_samples = 256.0;
  if (rp.render_flags & 32u) != 0u {
    samples_per_unit = 128.0;
    min_samples = 48.0;
    max_samples = 168.0;
  }
  let N       = i32(clamp(ray_len * samples_per_unit, min_samples, max_samples));
  let step    = (t_end - t_start) / f32(N);

  var acc_rgb   = vec3f(0.0);
  var acc_alpha = 0.0;

  for (var i = 0; i < N; i++) {
    let t   = t_start + (f32(i) + 0.5) * step;
    let p   = ro + rd * t;
    let uvw = vec3f(p.x + 0.5, p.y + 0.5, p.z / max(rp.z_scale, 0.01) + 0.5);

    // Cross-section clipping: only render inside the cut box
    if !inside_cut_box(uvw) { continue; }

    let smp = volume_color(uvw);
    let a   = smp.a * (1.0 - acc_alpha);
    acc_rgb   += smp.rgb * a;
    acc_alpha += a;

    if acc_alpha > 0.98 { break; }
  }

  // Subtle cross-section plane glow at actual intersections with the clipped box.
  let z_scale  = max(rp.z_scale, 0.01);
  let ro_uvw   = vec3f(ro.x + 0.5, ro.y + 0.5, ro.z / z_scale + 0.5);
  let rd_uvw   = vec3f(rd.x, rd.y, rd.z / z_scale);
  let edge_glow =
    cut_plane_hit_glow(ro_uvw, rd_uvw, 0u, rp.cut_x, t_start, t_end) +
    cut_plane_hit_glow(ro_uvw, rd_uvw, 1u, rp.cut_y, t_start, t_end) +
    cut_plane_hit_glow(ro_uvw, rd_uvw, 2u, rp.cut_z, t_start, t_end);

  let plane_visibility = smoothstep(0.03, 0.22, acc_alpha);
  let final_rgb = acc_rgb + vec3f(0.22, 0.38, 0.85) * edge_glow * plane_visibility * (1.0 - acc_alpha);
  return vec4f(final_rgb, 1.0);
}
`;
