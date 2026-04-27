// ─── Constants ────────────────────────────────────────────────────────────────
const MAX_SIM_W = 1000;
const MAX_SIM_H = 1000;
const DEFAULT_SIM_W = 1000;
const DEFAULT_SIM_H = 1000;
const DEFAULT_VOL_W = 256;
const DEFAULT_VOL_H = 256;
const DEFAULT_VOL_D = 128;
const BASE_DT = 1 / 60;
const P_RANGE = 25.0;   // momentum normalisation range

const SIM_QUALITY = {
  low:  { w: 256,  h: 256  },
  med:  { w: 512,  h: 512  },
  high: { w: 1000, h: 1000 },
};

const VOL_QUALITY = {
  low:  { w: 128, h: 128 },
  med:  { w: 192, h: 192 },
  high: { w: 256, h: 256 },
};

// ─── Tiny mat4 library ────────────────────────────────────────────────────────
function mat4Perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0,                        0,
    0,          f, 0,                        0,
    0,          0, (far + near) * nf,       -1,
    0,          0, 2 * far * near * nf,      0,
  ]);
}

function mat4LookAt(eye, center, up) {
  const ex=eye[0],ey=eye[1],ez=eye[2];
  const cx=center[0],cy=center[1],cz=center[2];
  let fx=cx-ex, fy=cy-ey, fz=cz-ez;
  let len = 1/Math.sqrt(fx*fx+fy*fy+fz*fz);
  fx*=len; fy*=len; fz*=len;
  let rx=fy*up[2]-fz*up[1], ry=fz*up[0]-fx*up[2], rz=fx*up[1]-fy*up[0];
  len = 1/Math.sqrt(rx*rx+ry*ry+rz*rz);
  rx*=len; ry*=len; rz*=len;
  const ux=ry*fz-rz*fy, uy=rz*fx-rx*fz, uz=rx*fy-ry*fx;
  return new Float32Array([
    rx, ux, -fx, 0,
    ry, uy, -fy, 0,
    rz, uz, -fz, 0,
    -(rx*ex+ry*ey+rz*ez), -(ux*ex+uy*ey+uz*ez), fx*ex+fy*ey+fz*ez, 1,
  ]);
}

function mat4Mul(a, b) {
  const out = new Float32Array(16);
  for (let i=0;i<4;i++) for (let j=0;j<4;j++) {
    let s=0; for (let k=0;k<4;k++) s+=a[i+k*4]*b[k+j*4]; out[i+j*4]=s;
  }
  return out;
}

function mat4Inv(m) {
  const inv = new Float32Array(16);
  const det =
    m[0]*(m[5]*(m[10]*m[15]-m[11]*m[14])-m[6]*(m[9]*m[15]-m[11]*m[13])+m[7]*(m[9]*m[14]-m[10]*m[13]))-
    m[1]*(m[4]*(m[10]*m[15]-m[11]*m[14])-m[6]*(m[8]*m[15]-m[11]*m[12])+m[7]*(m[8]*m[14]-m[10]*m[12]))+
    m[2]*(m[4]*(m[9] *m[15]-m[11]*m[13])-m[5]*(m[8]*m[15]-m[11]*m[12])+m[7]*(m[8]*m[13]-m[9] *m[12]))-
    m[3]*(m[4]*(m[9] *m[14]-m[10]*m[13])-m[5]*(m[8]*m[14]-m[10]*m[12])+m[6]*(m[8]*m[13]-m[9] *m[12]));
  if (Math.abs(det) < 1e-15) return m;
  const id = 1/det;
  inv[0] = id*(m[5]*(m[10]*m[15]-m[11]*m[14])-m[6]*(m[9]*m[15]-m[11]*m[13])+m[7]*(m[9]*m[14]-m[10]*m[13]));
  inv[1] =-id*(m[1]*(m[10]*m[15]-m[11]*m[14])-m[2]*(m[9]*m[15]-m[11]*m[13])+m[3]*(m[9]*m[14]-m[10]*m[13]));
  inv[2] = id*(m[1]*(m[6] *m[15]-m[7] *m[14])-m[2]*(m[5]*m[15]-m[7] *m[13])+m[3]*(m[5]*m[14]-m[6] *m[13]));
  inv[3] =-id*(m[1]*(m[6] *m[11]-m[7] *m[10])-m[2]*(m[5]*m[11]-m[7] *m[9] )+m[3]*(m[5]*m[10]-m[6] *m[9]));
  inv[4] =-id*(m[4]*(m[10]*m[15]-m[11]*m[14])-m[6]*(m[8]*m[15]-m[11]*m[12])+m[7]*(m[8]*m[14]-m[10]*m[12]));
  inv[5] = id*(m[0]*(m[10]*m[15]-m[11]*m[14])-m[2]*(m[8]*m[15]-m[11]*m[12])+m[3]*(m[8]*m[14]-m[10]*m[12]));
  inv[6] =-id*(m[0]*(m[6] *m[15]-m[7] *m[14])-m[2]*(m[4]*m[15]-m[7] *m[12])+m[3]*(m[4]*m[14]-m[6] *m[12]));
  inv[7] = id*(m[0]*(m[6] *m[11]-m[7] *m[10])-m[2]*(m[4]*m[11]-m[7] *m[8] )+m[3]*(m[4]*m[10]-m[6] *m[8]));
  inv[8] = id*(m[4]*(m[9] *m[15]-m[11]*m[13])-m[5]*(m[8]*m[15]-m[11]*m[12])+m[7]*(m[8]*m[13]-m[9]*m[12]));
  inv[9] =-id*(m[0]*(m[9] *m[15]-m[11]*m[13])-m[1]*(m[8]*m[15]-m[11]*m[12])+m[3]*(m[8]*m[13]-m[9]*m[12]));
  inv[10]= id*(m[0]*(m[5] *m[15]-m[7] *m[13])-m[1]*(m[4]*m[15]-m[7] *m[12])+m[3]*(m[4]*m[13]-m[5]*m[12]));
  inv[11]=-id*(m[0]*(m[5] *m[11]-m[7] *m[9] )-m[1]*(m[4]*m[11]-m[7] *m[8] )+m[3]*(m[4]*m[9] -m[5]*m[8]));
  inv[12]=-id*(m[4]*(m[9] *m[14]-m[10]*m[13])-m[5]*(m[8]*m[14]-m[10]*m[12])+m[6]*(m[8]*m[13]-m[9]*m[12]));
  inv[13]= id*(m[0]*(m[9] *m[14]-m[10]*m[13])-m[1]*(m[8]*m[14]-m[10]*m[12])+m[2]*(m[8]*m[13]-m[9]*m[12]));
  inv[14]=-id*(m[0]*(m[5] *m[14]-m[6] *m[13])-m[1]*(m[4]*m[14]-m[6] *m[12])+m[2]*(m[4]*m[13]-m[5]*m[12]));
  inv[15]= id*(m[0]*(m[5] *m[10]-m[6] *m[9] )-m[1]*(m[4]*m[10]-m[6] *m[8] )+m[2]*(m[4]*m[9] -m[5]*m[8]));
  return inv;
}

// ─── Orbit Camera ─────────────────────────────────────────────────────────────
class OrbitCamera {
  constructor() {
    this.azimuth  = 0.6;
    this.elevation= 0.4;
    this.radius   = 2.0;
    this.fov      = 60 * Math.PI / 180;
    this.aspect   = 1;
    this.target   = [0, 0, 0];
  }
  position() {
    const ce = Math.cos(this.elevation), se = Math.sin(this.elevation);
    const ca = Math.cos(this.azimuth),   sa = Math.sin(this.azimuth);
    return [
      this.target[0] + this.radius*ce*sa,
      this.target[1] + this.radius*se,
      this.target[2] + this.radius*ce*ca,
    ];
  }
  invViewProj() {
    const pos  = this.position();
    const view = mat4LookAt(pos, this.target, [0,1,0]);
    const proj = mat4Perspective(this.fov, this.aspect, 0.01, 100);
    return mat4Inv(mat4Mul(proj, view));
  }
  pan(dx, dy) {
    const pos = this.position();
    let fx = this.target[0] - pos[0], fy = this.target[1] - pos[1], fz = this.target[2] - pos[2];
    let len = 1 / Math.hypot(fx, fy, fz);
    fx *= len; fy *= len; fz *= len;
    let rx = fy * 0 - fz * 1, ry = fz * 0 - fx * 0, rz = fx * 1 - fy * 0;
    len = 1 / Math.hypot(rx, ry, rz);
    rx *= len; ry *= len; rz *= len;
    const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
    const s = this.radius * 0.0015;
    this.target[0] += (-dx * rx + dy * ux) * s;
    this.target[1] += (-dx * ry + dy * uy) * s;
    this.target[2] += (-dx * rz + dy * uz) * s;
  }
}

// ─── Main App ─────────────────────────────────────────────────────────────────
class PendulumViz {
  constructor() {
    this.canvas    = document.getElementById('canvas');
    this.camera    = new OrbitCamera();
    this.mode      = '2d';           // '2d' | '3d'
    this.paused    = false;
    this.currentZ  = 0;              // current volume ring-buffer write position
    this.frameCount= 0;
    this.lastFrameTime = performance.now();
    this.frameMsEMA = 16.7;
    this.autoQualityCooldown = 0;
    this.simW      = DEFAULT_SIM_W;
    this.simH      = DEFAULT_SIM_H;
    this.volW      = DEFAULT_VOL_W;
    this.volH      = DEFAULT_VOL_H;
    this.volD      = DEFAULT_VOL_D;
    this.zMode     = 0;              // 0=time, 1=baked parameter sweep
    this.baking    = false;
    this.uniformCache = {};

    // UI params
    this.params = {
      dt:         BASE_DT,
      steps:      2,
      th1Center:  0.0,
      th2Center:  0.0,
      th1Range:   2 * Math.PI,
      th2Range:   2 * Math.PI,
      pendulumSize: 1.0,
      channel:    0,
      density:    3.0,
      brightness: 1.2,
      cutX:       1.0,
      cutY:       1.0,
      cutZ:       1.0,
      timeOffset: 0.0,
      zAxis:      0,
      zRange:     2.0,
      bakeSteps:  30,
      opacityPower: 2.5,
      opacityScale: 0.12,
      hueOffset:  0.0,
      hueFrequency: 1.0,
      formulaMode: 0,
      colorMode:   0,
      invertClean: false,
      invertContrast: false,
      invertOpacity: false,
      noiseFade:  0.0,
      zScale:     1.0,
      autoQuality: true,
    };
  }

  async init() {
    if (!navigator.gpu) {
      document.getElementById('error').textContent =
        'WebGPU not supported. Please use Chrome 113+ or Edge 113+.';
      document.getElementById('error').style.display = 'block';
      return;
    }

    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      document.getElementById('error').textContent = 'No WebGPU adapter found.';
      document.getElementById('error').style.display = 'block';
      return;
    }

    this.device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: MAX_SIM_W * MAX_SIM_H * 16,
        maxBufferSize:               MAX_SIM_W * MAX_SIM_H * 16,
      },
    });

    const format = navigator.gpu.getPreferredCanvasFormat();
    this.presentationFormat = format;
    this.ctx = this.canvas.getContext('webgpu');
    this.ctx.configure({
      device: this.device,
      format,
      alphaMode: 'opaque',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });

    this._createBuffers();
    this._createTextures();
    await this._createPipelines(format);
    this._createBindGroups();
    this._setupCamera();
    this._setupUI();

    this._dispatchInit();
    this._loop();
  }

  // ── Buffers & Textures ──────────────────────────────────────────────────────
  _createBuffers() {
    const dev = this.device;

    this.stateBuf?.destroy();
    this.simParamsBuf?.destroy();
    this.encParamsBuf?.destroy();
    this.cameraBuf?.destroy();
    this.renderParamsBuf?.destroy();
    this.render2dParamsBuf?.destroy();

    // Simulation state: simW×simH × vec4f
    this.stateBuf = dev.createBuffer({
      size:  this.simW * this.simH * 16,
      usage: GPUBufferUsage.STORAGE,
    });

    // SimParams uniform (48 bytes)
    this.simParamsBuf = dev.createBuffer({
      size:  48,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // EncParams uniform (48 bytes)
    this.encParamsBuf = dev.createBuffer({
      size:  48,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Camera uniform (80 bytes: mat4 + vec3 + pad)
    this.cameraBuf = dev.createBuffer({
      size:  80,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // RenderParams uniform (64 bytes)
    this.renderParamsBuf = dev.createBuffer({
      size:  64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // 2D RenderParams uniform (32 bytes)
    this.render2dParamsBuf = dev.createBuffer({
      size:  32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  _createTextures() {
    const dev = this.device;

    this.dispTex?.destroy();
    this.volTex?.destroy();

    // 2D display texture (current sim frame → display)
    this.dispTex = dev.createTexture({
      size:      [this.volW, this.volH],
      format:    'rgba16float',
      usage:     GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });

    // 3D volume texture (time history ring buffer)
    this.volTex = dev.createTexture({
      size:      [this.volW, this.volH, this.volD],
      dimension: '3d',
      format:    'rgba16float',
      usage:     GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });

    // Samplers
    this.linearSampler = dev.createSampler({
      magFilter:    'linear',
      minFilter:    'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      addressModeW: 'repeat',
    });
  }

  // ── Pipelines ───────────────────────────────────────────────────────────────
  async _createPipelines(format) {
    const dev = this.device;

    const simMod = dev.createShaderModule({ code: SIMULATE_WGSL });
    const encMod = dev.createShaderModule({ code: ENCODE_WGSL });
    const r2dMod = dev.createShaderModule({ code: RENDER_2D_WGSL });
    const r3dMod = dev.createShaderModule({ code: RENDER_3D_WGSL });

    this.initPipeline = dev.createComputePipeline({
      layout:  'auto',
      compute: { module: simMod, entryPoint: 'init_sim' },
    });
    this.stepPipeline = dev.createComputePipeline({
      layout:  'auto',
      compute: { module: simMod, entryPoint: 'step_sim' },
    });
    this.encDispPipeline = dev.createComputePipeline({
      layout:  'auto',
      compute: { module: encMod, entryPoint: 'encode_display' },
    });
    this.encVolPipeline = dev.createComputePipeline({
      layout:  'auto',
      compute: { module: encMod, entryPoint: 'encode_volume' },
    });
    this.render2dPipeline = dev.createRenderPipeline({
      layout:   'auto',
      vertex:   { module: r2dMod, entryPoint: 'vs_main' },
      fragment: { module: r2dMod, entryPoint: 'fs_main',
                  targets: [{ format }] },
    });
    this.render3dPipeline = dev.createRenderPipeline({
      layout:   'auto',
      vertex:   { module: r3dMod, entryPoint: 'vs_main' },
      fragment: { module: r3dMod, entryPoint: 'fs_main',
                  targets: [{ format }] },
    });
  }

  // ── Bind Groups ─────────────────────────────────────────────────────────────
  _createBindGroups() {
    const dev = this.device;

    // Shared sim-state binding (used by init + step + encode pipelines)
    const simBGL = this.initPipeline.getBindGroupLayout(0);
    this.simBG = dev.createBindGroup({
      layout:  simBGL,
      entries: [
        { binding: 0, resource: { buffer: this.stateBuf } },
        { binding: 1, resource: { buffer: this.simParamsBuf } },
      ],
    });
    this.stepBG = dev.createBindGroup({
      layout:  this.stepPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.stateBuf } },
        { binding: 1, resource: { buffer: this.simParamsBuf } },
      ],
    });

    // Encode bind groups. Auto layouts omit storage textures unused by each entry point.
    this.encDispBG = dev.createBindGroup({
      layout:  this.encDispPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.stateBuf } },
        { binding: 1, resource: this.dispTex.createView() },
        { binding: 3, resource: { buffer: this.encParamsBuf } },
      ],
    });
    this.encVolBG = dev.createBindGroup({
      layout:  this.encVolPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.stateBuf } },
        { binding: 2, resource: this.volTex.createView({ dimension: '3d' }) },
        { binding: 3, resource: { buffer: this.encParamsBuf } },
      ],
    });

    // 2D render bind group
    this.render2dBG = dev.createBindGroup({
      layout:  this.render2dPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.dispTex.createView() },
        { binding: 1, resource: this.linearSampler },
        { binding: 2, resource: { buffer: this.render2dParamsBuf } },
      ],
    });

    // 3D render bind group
    this.render3dBG = dev.createBindGroup({
      layout:  this.render3dPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.cameraBuf } },
        { binding: 1, resource: { buffer: this.renderParamsBuf } },
        { binding: 2, resource: this.volTex.createView({ dimension: '3d' }) },
        { binding: 3, resource: this.linearSampler },
      ],
    });
  }

  // ── Uniform Uploads ─────────────────────────────────────────────────────────
  _invalidateUniforms() {
    this.uniformCache = {};
  }

  _uploadSimParams(zAxis = 0, zValue = 0, steps = this.params.steps, force = false) {
    const p = this.params;
    const key = [
      p.dt, steps, this.simW, this.simH, p.th1Center, p.th2Center,
      p.th1Range, p.th2Range, p.timeOffset, zAxis, zValue, p.pendulumSize,
    ].join('|');
    if (!force && this.uniformCache.sim === key) return;
    this.uniformCache.sim = key;
    const buf = new ArrayBuffer(48);
    const v   = new DataView(buf);
    v.setFloat32(0,  p.dt,        true);
    v.setUint32 (4,  steps,       true);
    v.setUint32 (8,  this.simW,   true);
    v.setUint32 (12, this.simH,   true);
    v.setFloat32(16, p.th1Center, true);
    v.setFloat32(20, p.th2Center, true);
    v.setFloat32(24, p.th1Range,  true);
    v.setFloat32(28, p.th2Range,  true);
    v.setFloat32(32, p.timeOffset,true);
    v.setUint32 (36, zAxis,       true);
    v.setFloat32(40, zValue,      true);
    v.setFloat32(44, p.pendulumSize, true);
    this.device.queue.writeBuffer(this.simParamsBuf, 0, buf);
  }

  _uploadEncParams(force = false) {
    const key = [this.volW, this.volH, this.currentZ, this.simW, this.simH, P_RANGE].join('|');
    if (!force && this.uniformCache.enc === key) return;
    this.uniformCache.enc = key;
    const buf = new ArrayBuffer(48);
    const v   = new DataView(buf);
    v.setUint32 (0,  this.volW,       true);
    v.setUint32 (4,  this.volH,       true);
    v.setUint32 (8,  this.currentZ,   true);
    v.setUint32 (12, this.simW,       true);
    v.setUint32 (16, this.simH,       true);
    v.setUint32 (20, 0,               true); // padding
    v.setUint32 (24, 0,               true);
    v.setUint32 (28, 0,               true);
    v.setFloat32(32, P_RANGE,         true);
    v.setFloat32(36, 0,               true);
    v.setFloat32(40, 0,               true);
    v.setFloat32(44, 0,               true);
    this.device.queue.writeBuffer(this.encParamsBuf, 0, buf);
  }

  _uploadCameraParams(force = false) {
    const cam = this.camera;
    const key = [
      cam.azimuth, cam.elevation, cam.radius, cam.aspect,
      cam.target[0], cam.target[1], cam.target[2],
    ].map(v => Number(v).toFixed(5)).join('|');
    if (!force && this.uniformCache.camera === key) return;
    this.uniformCache.camera = key;
    const inv  = this.camera.invViewProj();
    const pos  = this.camera.position();
    const buf  = new ArrayBuffer(80);
    const f32  = new Float32Array(buf);
    f32.set(inv, 0);         // 64 bytes
    f32[16] = pos[0];
    f32[17] = pos[1];
    f32[18] = pos[2];
    f32[19] = 0;
    this.device.queue.writeBuffer(this.cameraBuf, 0, buf);
  }

  _uploadRenderParams(force = false) {
    const p   = this.params;
    const renderFlags =
      p.colorMode |
      (p.invertClean ? 2 : 0) |
      (p.invertContrast ? 4 : 0) |
      (p.invertOpacity ? 8 : 0);
    const render3dKey = [
      p.cutX, p.cutY, p.cutZ, this.currentZ, this.volD, p.density, p.brightness,
      p.channel, this.zMode, p.opacityPower, p.opacityScale, p.hueOffset,
      p.hueFrequency, p.formulaMode, p.noiseFade, p.zScale, renderFlags,
    ].join('|');
    const render2dKey = [
      p.channel, p.brightness, p.hueOffset, p.hueFrequency,
      p.formulaMode, p.noiseFade, renderFlags,
    ].join('|');

    if (force || this.uniformCache.render3d !== render3dKey) {
      this.uniformCache.render3d = render3dKey;
      const buf = new ArrayBuffer(64);
      const v   = new DataView(buf);
      v.setFloat32(0,  p.cutX,                          true);
      v.setFloat32(4,  p.cutY,                          true);
      v.setFloat32(8,  p.cutZ,                          true);
      v.setFloat32(12, this.currentZ / this.volD,       true);
      v.setFloat32(16, p.density,                       true);
      v.setFloat32(20, p.brightness,                    true);
      v.setUint32 (24, p.channel,                       true);
      v.setUint32 (28, this.zMode,                      true);
      v.setFloat32(32, p.opacityPower,                  true);
      v.setFloat32(36, p.opacityScale,                  true);
      v.setFloat32(40, p.hueOffset,                     true);
      v.setFloat32(44, p.hueFrequency,                  true);
      v.setUint32 (48, p.formulaMode,                   true);
      v.setFloat32(52, p.noiseFade,                     true);
      v.setFloat32(56, p.zScale,                        true);
      v.setUint32 (60, renderFlags,                     true);
      this.device.queue.writeBuffer(this.renderParamsBuf, 0, buf);
    }

    if (force || this.uniformCache.render2d !== render2dKey) {
      this.uniformCache.render2d = render2dKey;
      const buf2 = new ArrayBuffer(32);
      const v2   = new DataView(buf2);
      v2.setUint32(0, p.channel,    true);
      v2.setFloat32(4, p.brightness, true);
      v2.setFloat32(8, p.hueOffset, true);
      v2.setFloat32(12, p.hueFrequency, true);
      v2.setUint32(16, p.formulaMode, true);
      v2.setFloat32(20, p.noiseFade, true);
      v2.setUint32(24, renderFlags, true);
      v2.setUint32(28, 0, true);
      this.device.queue.writeBuffer(this.render2dParamsBuf, 0, buf2);
    }
  }

  // ── Dispatch helpers ────────────────────────────────────────────────────────
  _dispatchInit(zAxis = 0, zValue = 0) {
    this._uploadSimParams(zAxis, zValue, this.params.steps, true);
    const enc  = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.initPipeline);
    pass.setBindGroup(0, this.simBG);
    pass.dispatchWorkgroups(Math.ceil(this.simW / 16), Math.ceil(this.simH / 16));
    pass.end();
    this.device.queue.submit([enc.finish()]);
    this.currentZ = 0;
  }

  _recreateResources() {
    this._invalidateUniforms();
    this._createBuffers();
    this._createTextures();
    this._createBindGroups();
    this.zMode = 0;
    this.currentZ = 0;
    this.frameCount = 0;
    this.frameMsEMA = 16.7;
    this.autoQualityCooldown = 120;
    this._dispatchInit();
  }

  _nextFrame() {
    return new Promise(resolve => requestAnimationFrame(resolve));
  }

  async _bakeParamSweep() {
    if (this.params.zAxis === 0 || this.baking) return;
    this.baking = true;
    this.zMode = 1;
    this.paused = true;
    const pauseBtn = document.getElementById('btn-pause');
    const bakeBtn = document.getElementById('btn-bake');
    pauseBtn.textContent = 'Resume';
    pauseBtn.classList.add('active');
    bakeBtn.disabled = true;
    bakeBtn.textContent = 'Building...';

    try {
      for (let z = 0; z < this.volD; z++) {
        const t = this.volD <= 1 ? 0 : z / (this.volD - 1);
        const zValue = (t - 0.5) * this.params.zRange;
        this.currentZ = z;
        this._uploadSimParams(this.params.zAxis, zValue, this.params.bakeSteps);
        this._uploadEncParams();

        const enc = this.device.createCommandEncoder();
        {
          const pass = enc.beginComputePass();
          pass.setPipeline(this.initPipeline);
          pass.setBindGroup(0, this.simBG);
          pass.dispatchWorkgroups(Math.ceil(this.simW / 16), Math.ceil(this.simH / 16));
          pass.end();
        }
        {
          const pass = enc.beginComputePass();
          pass.setPipeline(this.stepPipeline);
          pass.setBindGroup(0, this.stepBG);
          pass.dispatchWorkgroups(Math.ceil(this.simW / 16), Math.ceil(this.simH / 16));
          pass.end();
        }
        {
          const pass = enc.beginComputePass();
          pass.setPipeline(this.encVolPipeline);
          pass.setBindGroup(0, this.encVolBG);
          pass.dispatchWorkgroups(Math.ceil(this.volW / 16), Math.ceil(this.volH / 16));
          pass.end();
        }
        this.device.queue.submit([enc.finish()]);

        if (z % 4 === 0 || z === this.volD - 1) {
          bakeBtn.textContent = `Build ${Math.round((z + 1) / this.volD * 100)}%`;
          await this.device.queue.onSubmittedWorkDone();
          await this._nextFrame();
        }
      }

      await this.device.queue.onSubmittedWorkDone();
    } finally {
      this.currentZ = 0;
      this.baking = false;
      bakeBtn.disabled = false;
      bakeBtn.textContent = 'Build';
    }
    const cutZLabel = document.getElementById('cut-z-label');
    cutZLabel.textContent = 'Z';
    cutZLabel.title = 'Clip plane along the baked z parameter axis.';
    this._render();
  }

  async _saveScreenshot() {
    const width = this.canvas.width;
    const height = this.canvas.height;
    const bytesPerPixel = 4;
    const bytesPerRow = Math.ceil(width * bytesPerPixel / 256) * 256;
    const readSize = bytesPerRow * height;

    this._uploadCameraParams();
    this._uploadRenderParams();

    const texture = this.device.createTexture({
      size: [width, height],
      format: this.presentationFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const readBuffer = this.device.createBuffer({
      size: readSize,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const enc = this.device.createCommandEncoder();
    this._recordRenderPass(enc, texture.createView());
    enc.copyTextureToBuffer(
      { texture },
      { buffer: readBuffer, bytesPerRow, rowsPerImage: height },
      { width, height }
    );
    this.device.queue.submit([enc.finish()]);
    await readBuffer.mapAsync(GPUMapMode.READ);

    const mapped = new Uint8Array(readBuffer.getMappedRange());
    const pixels = new Uint8ClampedArray(width * height * 4);
    const isBGRA = this.presentationFormat.startsWith('bgra');
    for (let y = 0; y < height; y++) {
      const srcRow = y * bytesPerRow;
      const dstRow = y * width * 4;
      for (let x = 0; x < width; x++) {
        const src = srcRow + x * 4;
        const dst = dstRow + x * 4;
        pixels[dst + 0] = isBGRA ? mapped[src + 2] : mapped[src + 0];
        pixels[dst + 1] = mapped[src + 1];
        pixels[dst + 2] = isBGRA ? mapped[src + 0] : mapped[src + 2];
        pixels[dst + 3] = mapped[src + 3];
      }
    }

    const out = document.createElement('canvas');
    out.width = width;
    out.height = height;
    out.getContext('2d').putImageData(new ImageData(pixels, width, height), 0, 0);
    out.toBlob(blob => {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `pendulum-${Date.now()}.png`;
      a.click();
      URL.revokeObjectURL(a.href);
    }, 'image/png');

    readBuffer.unmap();
    readBuffer.destroy();
    texture.destroy();
  }

  // ── Render Loop ─────────────────────────────────────────────────────────────
  _loop() {
    requestAnimationFrame(() => this._loop());
    this._updateFrameStats();

    if (this.baking) { this._render(); return; }
    if (this.paused) { this._render(); return; }
    this._maybeAutoQuality();

    this._uploadSimParams();
    this._uploadEncParams();
    this._uploadCameraParams();
    this._uploadRenderParams();

    const enc = this.device.createCommandEncoder();

    // 1. Step simulation
    {
      const pass = enc.beginComputePass();
      pass.setPipeline(this.stepPipeline);
      pass.setBindGroup(0, this.stepBG);
      pass.dispatchWorkgroups(Math.ceil(this.simW / 16), Math.ceil(this.simH / 16));
      pass.end();
    }

    // 2. Encode display texture (for 2D mode)
    {
      const pass = enc.beginComputePass();
      pass.setPipeline(this.encDispPipeline);
      pass.setBindGroup(0, this.encDispBG);
      pass.dispatchWorkgroups(Math.ceil(this.volW / 16), Math.ceil(this.volH / 16));
      pass.end();
    }

    // 3. Encode volume slice only when the 3D time volume is visible.
    if (this.mode === '3d' && this.zMode === 0 && this.frameCount % 2 === 0) {
      const pass = enc.beginComputePass();
      pass.setPipeline(this.encVolPipeline);
      pass.setBindGroup(0, this.encVolBG);
      pass.dispatchWorkgroups(Math.ceil(this.volW / 16), Math.ceil(this.volH / 16));
      pass.end();
      this.currentZ = (this.currentZ + 1) % this.volD;
    }

    // 4. Render
    this._recordRenderPass(enc, this.ctx.getCurrentTexture().createView());

    this.device.queue.submit([enc.finish()]);
    this.frameCount++;
  }

  _updateFrameStats() {
    const now = performance.now();
    const dt = now - this.lastFrameTime;
    this.lastFrameTime = now;
    this.frameMsEMA = this.frameMsEMA * 0.95 + dt * 0.05;
    if (this.autoQualityCooldown > 0) this.autoQualityCooldown--;
  }

  _maybeAutoQuality() {
    if (!this.params.autoQuality || this.autoQualityCooldown > 0 || this.frameMsEMA < 42) return;

    const simSelect = document.getElementById('sim-quality');
    const volSelect = document.getElementById('vol-quality');
    if (this.simW > SIM_QUALITY.med.w) {
      simSelect.value = 'med';
      this.simW = SIM_QUALITY.med.w;
      this.simH = SIM_QUALITY.med.h;
    } else if (this.simW > SIM_QUALITY.low.w) {
      simSelect.value = 'low';
      this.simW = SIM_QUALITY.low.w;
      this.simH = SIM_QUALITY.low.h;
    } else if (this.mode === '3d' && this.volW > VOL_QUALITY.med.w) {
      volSelect.value = 'med';
      this.volW = VOL_QUALITY.med.w;
      this.volH = VOL_QUALITY.med.h;
    } else if (this.mode === '3d' && this.volW > VOL_QUALITY.low.w) {
      volSelect.value = 'low';
      this.volW = VOL_QUALITY.low.w;
      this.volH = VOL_QUALITY.low.h;
    } else {
      this.autoQualityCooldown = 240;
      return;
    }

    this._recreateResources();
  }

  _render() {
    this._uploadCameraParams();
    this._uploadRenderParams();
    const enc  = this.device.createCommandEncoder();
    this._recordRenderPass(enc, this.ctx.getCurrentTexture().createView());
    this.device.queue.submit([enc.finish()]);
  }

  _recordRenderPass(enc, view) {
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view, loadOp: 'clear', storeOp: 'store',
        clearValue: { r: 0.04, g: 0.04, b: 0.08, a: 1 },
      }],
    });
    if (this.mode === '2d') {
      pass.setPipeline(this.render2dPipeline);
      pass.setBindGroup(0, this.render2dBG);
    } else {
      pass.setPipeline(this.render3dPipeline);
      pass.setBindGroup(0, this.render3dBG);
    }
    pass.draw(6);
    pass.end();
  }

  // ── Camera orbit ────────────────────────────────────────────────────────────
  _setupCamera() {
    const canvas = this.canvas;
    let drag = false, pan = false, lastX = 0, lastY = 0;

    canvas.addEventListener('mousedown', e => {
      if (this.mode !== '3d') return;
      drag = true; pan = e.button === 2 || e.shiftKey; lastX = e.clientX; lastY = e.clientY;
    });
    canvas.addEventListener('contextmenu', e => e.preventDefault());
    window.addEventListener('mousemove', e => {
      if (!drag) return;
      const dx = e.clientX - lastX, dy = e.clientY - lastY;
      lastX = e.clientX; lastY = e.clientY;
      if (pan || e.shiftKey) {
        this.camera.pan(dx, dy);
      } else {
        this.camera.azimuth   -= dx * 0.005;
        this.camera.elevation  = Math.max(-1.4, Math.min(1.4,
          this.camera.elevation + dy * 0.005));
      }
    });
    window.addEventListener('mouseup', () => { drag = false; pan = false; });
    canvas.addEventListener('wheel', e => {
      if (this.mode !== '3d') return;
      this.camera.radius = Math.max(0.8, Math.min(5,
        this.camera.radius + e.deltaY * 0.002));
    }, { passive: true });

    // Touch orbit
    let lastTouchDist = 0;
    canvas.addEventListener('touchstart', e => {
      if (this.mode !== '3d') return;
      if (e.touches.length === 1) { drag = true; pan = false; lastX = e.touches[0].clientX; lastY = e.touches[0].clientY; }
      if (e.touches.length === 2) lastTouchDist = Math.hypot(e.touches[0].clientX-e.touches[1].clientX, e.touches[0].clientY-e.touches[1].clientY);
    }, { passive: true });
    canvas.addEventListener('touchmove', e => {
      if (this.mode !== '3d') return;
      if (e.touches.length === 1 && drag) {
        const dx = e.touches[0].clientX - lastX, dy = e.touches[0].clientY - lastY;
        lastX = e.touches[0].clientX; lastY = e.touches[0].clientY;
        this.camera.azimuth   -= dx * 0.005;
        this.camera.elevation  = Math.max(-1.4, Math.min(1.4, this.camera.elevation + dy * 0.005));
      }
      if (e.touches.length === 2) {
        const d = Math.hypot(e.touches[0].clientX-e.touches[1].clientX, e.touches[0].clientY-e.touches[1].clientY);
        this.camera.radius = Math.max(0.8, Math.min(5, this.camera.radius * lastTouchDist / d));
        lastTouchDist = d;
      }
    }, { passive: true });
    canvas.addEventListener('touchend', () => { drag = false; pan = false; }, { passive: true });
  }

  // ── UI Bindings ─────────────────────────────────────────────────────────────
  _setupUI() {
    const p = this.params;
    let resetQueued = false;
    const setTimeMode = () => {
      this.zMode = 0;
      this.currentZ = 0;
      this.paused = false;
      const pauseBtn = document.getElementById('btn-pause');
      pauseBtn.textContent = 'Pause';
      pauseBtn.classList.remove('active');
      const cutZLabel = document.getElementById('cut-z-label');
      cutZLabel.textContent = 'Z';
      cutZLabel.title = 'Clip plane along z. In time mode this is history depth; in build mode this is the swept parameter axis.';
      this._dispatchInit();
    };
    const queueLiveReset = () => {
      if (resetQueued) return;
      resetQueued = true;
      requestAnimationFrame(() => {
        resetQueued = false;
        if (p.zAxis === 0) {
          setTimeMode();
        } else {
          this._bakeParamSweep();
        }
      });
    };

    const bind = (id, key, transform, display, afterInput = null) => {
      const el = document.getElementById(id);
      const lbl = document.getElementById(id + '-val');
      el.addEventListener('input', () => {
        p[key] = transform(el.value);
        if (lbl) lbl.textContent = display(el.value);
        if (afterInput) afterInput();
      });
      if (lbl) lbl.textContent = display(el.value);
    };
    const bindNumber = (id, key, transform, afterInput = null) => {
      const el = document.getElementById(id);
      el.addEventListener('input', () => {
        p[key] = transform(el.value);
        if (afterInput) afterInput();
      });
      p[key] = transform(el.value);
    };

    bind('speed',      'steps',      v => {
      const scale = parseFloat(v);
      p.dt = BASE_DT * Math.min(scale, 1);
      return Math.max(1, Math.round(Math.max(scale, 1) * 6));
    }, v => `${parseFloat(v).toFixed(2)}×`);
    bind('th1-range',  'th1Range',   v => v * Math.PI / 180, v => `±${Math.round(v/2)}°`, queueLiveReset);
    bind('th2-range',  'th2Range',   v => v * Math.PI / 180, v => `±${Math.round(v/2)}°`, queueLiveReset);
    bind('time-offset','timeOffset', v => parseFloat(v),     v => `${parseFloat(v).toFixed(1)}s`, queueLiveReset);
    bindNumber('pendulum-size', 'pendulumSize', v => Math.max(0.1, parseFloat(v) || 1));
    bind('density',    'density',    v => parseFloat(v),     v => parseFloat(v).toFixed(1));
    bind('brightness', 'brightness', v => parseFloat(v),     v => parseFloat(v).toFixed(1));
    bind('cut-x',      'cutX',       v => parseFloat(v),     v => `${Math.round(v*100)}%`);
    bind('cut-y',      'cutY',       v => parseFloat(v),     v => `${Math.round(v*100)}%`);
    bind('cut-z',      'cutZ',       v => parseFloat(v),     v => `${Math.round(v*100)}%`);
    bind('z-range',    'zRange',     v => parseFloat(v),     v => `±${(parseFloat(v)/2).toFixed(1)}`, () => {
      if (p.zAxis !== 0) queueLiveReset();
    });
    bind('bake-steps', 'bakeSteps',  v => Math.round(v),     v => `${Math.round(v)}`, () => {
      if (p.zAxis !== 0) queueLiveReset();
    });
    bind('opacity-power', 'opacityPower', v => parseFloat(v), v => parseFloat(v).toFixed(1));
    bind('opacity-scale', 'opacityScale', v => parseFloat(v), v => parseFloat(v).toFixed(2));
    bind('hue-offset', 'hueOffset', v => parseFloat(v), v => parseFloat(v).toFixed(2));
    bind('hue-frequency', 'hueFrequency', v => parseFloat(v), v => `${parseFloat(v).toFixed(2)}×`);
    bind('noise-fade', 'noiseFade', v => parseFloat(v), v => `${Math.round(parseFloat(v) * 100)}%`);
    bindNumber('z-scale', 'zScale', v => Math.max(0.25, parseFloat(v) || 1));
    document.getElementById('formula-mode').addEventListener('change', e => {
      p.formulaMode = parseInt(e.target.value);
    });
    document.getElementById('color-mode').addEventListener('change', e => {
      p.colorMode = parseInt(e.target.value);
    });
    document.getElementById('invert-clean').addEventListener('change', e => {
      p.invertClean = e.target.checked;
    });
    document.getElementById('invert-contrast').addEventListener('change', e => {
      p.invertContrast = e.target.checked;
    });
    document.getElementById('invert-opacity').addEventListener('change', e => {
      p.invertOpacity = e.target.checked;
    });

    document.getElementById('sim-quality').addEventListener('change', e => {
      const q = SIM_QUALITY[e.target.value];
      this.simW = q.w;
      this.simH = q.h;
      this._recreateResources();
    });
    document.getElementById('vol-quality').addEventListener('change', e => {
      const q = VOL_QUALITY[e.target.value];
      this.volW = q.w;
      this.volH = q.h;
      document.getElementById('z-depth').value = `${this.volD}`;
      this._recreateResources();
    });
    document.getElementById('auto-quality').addEventListener('change', e => {
      p.autoQuality = e.target.checked;
      this.autoQualityCooldown = 120;
    });
    document.getElementById('z-depth').addEventListener('change', e => {
      this.volD = parseInt(e.target.value);
      this._recreateResources();
    });
    document.getElementById('z-axis').addEventListener('change', e => {
      p.zAxis = parseInt(e.target.value);
      if (p.zAxis === 0) {
        setTimeMode();
      } else {
        this._bakeParamSweep();
      }
    });

    // Channel buttons
    document.querySelectorAll('.channel-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.channel-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        p.channel = parseInt(btn.dataset.ch);
      });
    });

    // Mode toggle
    document.getElementById('btn-2d').addEventListener('click', () => {
      this.mode = '2d';
      document.body.classList.add('is-2d');
      document.body.classList.remove('is-3d');
      document.getElementById('btn-2d').classList.add('active');
      document.getElementById('btn-3d').classList.remove('active');
      document.getElementById('camera-hint').style.display = 'none';
    });
    document.getElementById('btn-3d').addEventListener('click', () => {
      this.mode = '3d';
      document.body.classList.add('is-3d');
      document.body.classList.remove('is-2d');
      document.getElementById('btn-3d').classList.add('active');
      document.getElementById('btn-2d').classList.remove('active');
      document.getElementById('camera-hint').style.display = 'block';
    });

    // Reset
    document.getElementById('btn-reset').addEventListener('click', () => {
      this.currentZ = 0;
      document.getElementById('z-axis').value = '0';
      p.zAxis = 0;
      setTimeMode();
    });

    // Pause
    document.getElementById('btn-pause').addEventListener('click', function() {
      const app = window._pendulumApp;
      app.paused = !app.paused;
      this.textContent = app.paused ? 'Resume' : 'Pause';
      this.classList.toggle('active', app.paused);
    });

    document.getElementById('btn-bake').addEventListener('click', () => this._bakeParamSweep());
    document.getElementById('btn-shot').addEventListener('click', () => this._saveScreenshot());

    // Resize canvas to fit
    const resize = () => {
      const stage = document.querySelector('.stage');
      const stageWidth = stage ? stage.clientWidth : window.innerWidth;
      const s = Math.max(240, Math.min(stageWidth - 32, window.innerHeight - 64, 820));
      this.canvas.width  = s;
      this.canvas.height = s;
      this.camera.aspect = 1;
    };
    window.addEventListener('resize', resize);
    resize();
  }
}

// ─── Boot ─────────────────────────────────────────────────────────────────────
const app = new PendulumViz();
window._pendulumApp = app;
app.init();
