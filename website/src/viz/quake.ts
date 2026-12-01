// The Manhattan Beach page's 3-D viewer: one rupture, the three interfaces of
// the four-material earth, the aftershocks, and the static stress change as
// nested shells, in either earth (four layers, or a homogeneous half-space);
// and for context, the faults of SCEC's Community Fault Model nearest the
// hypocentre, each switched on and off by itself (studies/manhattan_beach/cfm.py).
//
// Nothing is computed here. The shells are level sets the Python side cut out
// of a stored stress grid (runs/la/code/web.py); this file only draws them.
// The arrays are flat little-endian binaries described by manifest.json:
// float32 xyz then uint32 triangles (then a per-triangle field for the fault
// and the interfaces). km, z up, x east, y north about the CI epicentre.
//
// Shells are LIT (MeshStandardMaterial): a level set carries one value, so
// what it has to show is its shape, and only light shows shape. The fault and
// the aftershocks are flat-coloured, because there the colour IS the quantity.
//
// Render on demand, like the rest of the site: a damped orbit loops while the
// pointer is down and never otherwise. State lives in the query string, so a
// view is a link.

import {
  AmbientLight, Box3, BufferAttribute, BufferGeometry, Color, DirectionalLight,
  DoubleSide, Float32BufferAttribute, Group, IcosahedronGeometry, InstancedMesh,
  LineBasicMaterial, LineSegments, Matrix4, Mesh, MeshBasicMaterial,
  MeshStandardMaterial, OctahedronGeometry, PerspectiveCamera, Plane,
  PMREMGenerator, Scene, SRGBColorSpace, Vector3, WebGLRenderer,
} from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";

// --- the payload ------------------------------------------------------------

interface FileEntry { file: string; bytes?: number; sha256?: string; vertices?: number; triangles?: number; }
interface Shell extends FileEntry { model: string; scalar: string; level_MPa: number; vertices: number; triangles: number; }
export interface Manifest {
  schema: number; units: string; view_half_km: number; plane?: string;
  event: { id: string; time: string; Mw: number; hypo: number[]; strike: number; dip: number; rake: number;
           L_km: number; W_km: number; mean_slip_m: number; };
  layers: { mu_GPa: number[]; lam_GPa: number[]; levels_at_walls: number[]; interface_2_3_flat_km: number; };
  receiver: { normal: number[]; slip: number[]; friction: number; };
  levels: Record<string, number[]>;
  files: { fault: FileEntry & { slip_max_m: number }; layers: FileEntry; aftershocks: FileEntry; coast: FileEntry; };
  shells: Shell[];
}
interface CfmFault { object: string; name: string; distance_km: number; depth_km: number[];
                     vertices: number; triangles: number; }
interface CfmManifest { source: string; doi: string; file: FileEntry; faults: CfmFault[]; }
interface Event { id: string; x: number; y: number; z: number; mag: number; t_h: number;
                  dcfs: number; vm: number; dcfs_h: number; vm_h: number; }

export type Model = "layers" | "homog";
export type Nodal = "a" | "b";
export type Scalar = "dcfs" | "vm";
export type Colour = "sign" | "time";
export type Preset = "oblique" | "strike" | "cross" | "top";

const MODEL_LABEL: Record<Model, string> = { layers: "four layers", homog: "homogeneous half-space" };
const PLANE_LABEL: Record<Nodal, string> = {
  a: "A: 95°/46°, dips SSW (the aftershocks' plane)", b: "B: 313°/51°, dips NE",
};
const PLANE_SHORT: Record<Nodal, string> = { a: "plane A (95°/46°)", b: "plane B (313°/51°)" };
const SCALAR_KEY: Record<Scalar, string> = { dcfs: "dcfs", vm: "von_mises" };
const SCALAR_LABEL: Record<Scalar, string> = { dcfs: "ΔCFS", vm: "von Mises" };
const DEPTH_KM = 24;                       // the stress grid's depth, and the frame's
const FOCUS_KM = 6, FOCUS_TOP = 4, FOCUS_DEEP = 20;   // the framed volume (km)

// Warm for an increase of Coulomb stress, cool for a decrease, one colour per
// rung from the outermost (palest, most transparent) to the innermost.
const WARM = [0xf5a25a, 0xee7a1f, 0xd2530a, 0x9c3304];
const COOL = [0x86b2ee, 0x4f8be0, 0x2a62c0, 0x163e8a];
const PURPLE = [0xbf9ee3, 0x9a6fcf, 0x7446b0, 0x4a1f80];
const OPACITY = [0.2, 0.35, 0.55, 0.85];   // outermost rung to innermost
const LAYER_COLOUR = [0xb08a55, 0x7d8a5a, 0x5e7189];    // interfaces 1|2, 2|3, 3|4
const POS = 0xe8710a, NEG = 0x1f6fd1;
// The CFM faults, nearest first: hues the shells, the interfaces and the rupture
// do not use. Six cannot all stay apart for every reader, so each is also named
// by its own switch, and a switch isolates it.
const FAULT_COLOUR = [0x0f8b7f, 0xb5338a, 0x4d9a1f, 0xc79a00, 0x3f3f46, 0xb91c1c];
const hex = (c: number) => `#${c.toString(16).padStart(6, "0")}`;

function ramp(t: number): Color {
  // a short viridis, for time
  const stops = [[0.267, 0.005, 0.329], [0.229, 0.322, 0.546], [0.128, 0.567, 0.551],
                 [0.369, 0.789, 0.383], [0.993, 0.906, 0.144]];
  const u = Math.min(Math.max(t, 0), 1) * (stops.length - 1);
  const i = Math.min(Math.floor(u), stops.length - 2), f = u - i;
  const c = stops[i].map((a, k) => a + f * (stops[i + 1][k] - a));
  return new Color().setRGB(c[0], c[1], c[2], SRGBColorSpace);
}

async function bin(url: string): Promise<ArrayBuffer> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.arrayBuffer();
}

/** float32 xyz (nv) then uint32 triangles (nt), then what follows. */
function meshOf(buf: ArrayBuffer, nv: number, nt: number) {
  const V = new Float32Array(buf, 0, 3 * nv);
  const T = new Uint32Array(buf, 12 * nv, 3 * nt);
  return { V, T, rest: 12 * nv + 12 * nt };
}

// --- the scene --------------------------------------------------------------

export class QuakeScene {
  readonly scene = new Scene();
  readonly camera = new PerspectiveCamera(34, 1, 0.01, 1e4);
  private renderer: WebGLRenderer;
  private controls: OrbitControls;
  private frame = new Group();
  private fault = new Group();
  private layers = new Group();
  private shells = new Group();
  private quakes = new Group();
  private cfm = new Group();      // the CFM faults: the same for both planes, kept across a switch
  private box = new Box3();       // what the camera frames: the stress structure, not the whole box
  private dir = new Vector3(1.0, -1.35, 0.85).normalize();
  private raf = 0;
  private w = 0; private h = 0; private dpr = 0;
  readonly cut = new Plane(new Vector3(-1, 0, 0), 1e6);
  private walls: Plane[];          // the view box's four sides: an interface stops at them
  private sea = new Plane(new Vector3(0, 0, -1), 0);   // the free surface: a fault onshore rises above it
  private strike = new Vector3(1, 0, 0);
  private hypo = new Vector3();
  man: Manifest;

  constructor(private el: HTMLElement, man: Manifest) {
    this.man = man;
    this.camera.up.set(0, 0, 1);
    this.renderer = new WebGLRenderer({ antialias: true });
    this.renderer.localClippingEnabled = true;
    el.appendChild(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.scene.background = new Color(0xffffff);
    const pmrem = new PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.add(new AmbientLight(0xffffff, 0.9));
    const key = new DirectionalLight(0xffffff, 1.6); key.position.set(0.6, -1.0, 1.2);
    const fill = new DirectionalLight(0xdfe8ff, 0.6); fill.position.set(-1.0, 0.6, 0.3);
    this.scene.add(key, fill);
    this.scene.add(this.frame, this.layers, this.cfm, this.shells, this.fault, this.quakes);
    const v = man.view_half_km;
    this.setManifest(man);
    this.walls = [new Plane(new Vector3(-1, 0, 0), v), new Plane(new Vector3(1, 0, 0), v),
                  new Plane(new Vector3(0, -1, 0), v), new Plane(new Vector3(0, 1, 0), v)];
    this.buildFrame();
    new ResizeObserver(() => this.resize()).observe(el);
    addEventListener("resize", () => this.resize());
    this.resize();
    this.start();
  }

  /** A rupture plane's manifest: its strike orients the cut and the presets,
   * its hypocentre centres the framed volume. What belongs to the plane before
   * it -- rupture, interfaces, aftershocks, shells -- is cleared; the frame and
   * the coastline are the same for both and stay. */
  setManifest(man: Manifest) {
    this.man = man;
    // about the 0.1 MPa shells' extent: +-6 km about the hypocentre, 4-20 km deep;
    // the view box's frame is drawn whole and may run out of the picture
    const [hx, hy] = man.event.hypo;
    this.box.set(new Vector3(hx - FOCUS_KM, hy - FOCUS_KM, -FOCUS_DEEP), new Vector3(hx + FOCUS_KM, hy + FOCUS_KM, -FOCUS_TOP));
    const st = (man.event.strike * Math.PI) / 180;
    this.strike.set(Math.sin(st), Math.cos(st), 0);
    this.hypo.set(man.event.hypo[0], man.event.hypo[1], man.event.hypo[2]);
    // keep s . p <= c: the far side along strike is cut away
    this.cut.normal.copy(this.strike).negate();
    this.seq++;                                   // a shell load still in flight is the old plane's
    for (const g of [this.fault, this.layers, this.quakes, this.shells]) {
      g.traverse((o) => {
        const m = o as Mesh;
        if (m.geometry && g !== this.shells) m.geometry.dispose();     // shell geometry stays cached
        if (m.material) (m.material as MeshBasicMaterial).dispose();
      });
      g.clear();
    }
    this.inst = null;
  }

  // --- furniture: the view box's frame ------------------------------------
  private buildFrame() {
    const v = this.man.view_half_km, d = -DEPTH_KM;
    const c = [[-v, -v], [v, -v], [v, v], [-v, v]];
    const p: number[] = [];
    for (let i = 0; i < 4; i++) {
      const [a, b] = [c[i], c[(i + 1) % 4]];
      p.push(a[0], a[1], 0, b[0], b[1], 0);           // the free surface's square
      p.push(a[0], a[1], d, b[0], b[1], d);           // the floor of the view
      p.push(a[0], a[1], 0, a[0], a[1], d);           // the four verticals
    }
    const g = new BufferGeometry();
    g.setAttribute("position", new Float32BufferAttribute(p, 3));
    this.frame.add(new LineSegments(g, new LineBasicMaterial({ color: 0xbbbbbb })));
  }

  addCoast(lines: number[][][]) {
    const v = this.man.view_half_km;
    const p: number[] = [];
    for (const l of lines) {
      for (let i = 0; i + 1 < l.length; i++) {
        const [a, b] = [l[i], l[i + 1]];
        if (Math.max(Math.abs(a[0]), Math.abs(a[1]), Math.abs(b[0]), Math.abs(b[1])) > v) continue;
        p.push(a[0], a[1], 0, b[0], b[1], 0);
      }
    }
    const g = new BufferGeometry();
    g.setAttribute("position", new Float32BufferAttribute(p, 3));
    this.frame.add(new LineSegments(g, new LineBasicMaterial({ color: 0x333333 })));
  }

  // --- the rupture: flat colour by slip, light (none) to dark (most) --------
  addFault(buf: ArrayBuffer) {
    const f = this.man.files.fault;
    const { V, T, rest } = meshOf(buf, f.vertices!, f.triangles!);
    const S = new Float32Array(buf, rest, f.triangles!);
    const pos = new Float32Array(9 * T.length / 3), col = new Float32Array(9 * T.length / 3);
    const c = new Color();
    for (let t = 0; t < T.length / 3; t++) {
      const u = S[t] / f.slip_max_m;
      // pale grey (no slip) to a deep red-brown (the most): light enough to see shells against
      c.setRGB(0.86 - 0.38 * u, 0.85 - 0.69 * u, 0.84 - 0.76 * u, SRGBColorSpace);
      for (let k = 0; k < 3; k++) {
        const i = T[3 * t + k];
        pos.set([V[3 * i], V[3 * i + 1], V[3 * i + 2]], 9 * t + 3 * k);
        col.set([c.r, c.g, c.b], 9 * t + 3 * k);
      }
    }
    const g = new BufferGeometry();
    g.setAttribute("position", new BufferAttribute(pos, 3));
    g.setAttribute("color", new BufferAttribute(col, 3));
    this.fault.add(new Mesh(g, new MeshBasicMaterial({ vertexColors: true, side: DoubleSide })));
    // the hypocentre
    const star = new Mesh(new OctahedronGeometry(0.22), new MeshBasicMaterial({ color: 0x111111 }));
    star.position.copy(this.hypo);
    this.fault.add(star);
    this.render();
  }

  // --- the interfaces: faint, translucent, cut with the shells -----------
  addLayers(buf: ArrayBuffer) {
    const f = this.man.files.layers;
    const { V, T, rest } = meshOf(buf, f.vertices!, f.triangles!);
    const W = new Uint8Array(buf, rest, f.triangles!);
    for (const which of [1, 2, 3]) {
      const idx: number[] = [];
      for (let t = 0; t < W.length; t++) if (W[t] === which) idx.push(T[3 * t], T[3 * t + 1], T[3 * t + 2]);
      const g = new BufferGeometry();
      g.setAttribute("position", new BufferAttribute(V, 3));
      g.setIndex(idx);
      g.computeVertexNormals();
      const m = new MeshStandardMaterial({
        color: LAYER_COLOUR[which - 1], transparent: true, opacity: 0.14, side: DoubleSide,
        depthWrite: false, roughness: 0.9, metalness: 0, clippingPlanes: [this.cut, ...this.walls],
      });
      const mesh = new Mesh(g, m);
      mesh.renderOrder = 1;
      this.layers.add(mesh);
    }
    this.render();
  }

  setLayers(on: boolean) { this.layers.visible = on; this.render(); }

  // --- the CFM faults: translucent, lit, each outlined along its own edges ----
  addCfm(cm: CfmManifest, buf: ArrayBuffer) {
    let off = 0;
    const clip = [this.cut, this.sea, ...this.walls];
    cm.faults.forEach((f, i) => {
      const V = new Float32Array(buf, off, 3 * f.vertices); off += 12 * f.vertices;
      const T = new Uint32Array(buf, off, 3 * f.triangles); off += 12 * f.triangles;
      const colour = FAULT_COLOUR[i % FAULT_COLOUR.length];
      const g = new BufferGeometry();
      g.setAttribute("position", new BufferAttribute(V, 3));
      g.setIndex(new BufferAttribute(T, 1));
      g.computeVertexNormals();
      const surface = new Mesh(g, new MeshStandardMaterial({
        color: colour, transparent: true, opacity: 0.26, side: DoubleSide, depthWrite: false,
        roughness: 0.8, metalness: 0, clippingPlanes: clip,
      }));
      surface.renderOrder = 1;
      // the outline: every edge that only one triangle has (a blind fault's top among them)
      const count = new Map<number, number>();
      const key = (a: number, b: number) => (a < b ? a * f.vertices + b : b * f.vertices + a);
      for (let t = 0; t < f.triangles; t++) for (let k = 0; k < 3; k++) {
        const e = key(T[3 * t + k], T[3 * t + (k + 1) % 3]);
        count.set(e, (count.get(e) ?? 0) + 1);
      }
      const p: number[] = [];
      for (const [e, n] of count) {
        if (n !== 1) continue;
        const a = Math.floor(e / f.vertices), b = e % f.vertices;
        p.push(V[3 * a], V[3 * a + 1], V[3 * a + 2], V[3 * b], V[3 * b + 1], V[3 * b + 2]);
      }
      const lg = new BufferGeometry();
      lg.setAttribute("position", new Float32BufferAttribute(p, 3));
      const edge = new LineSegments(lg, new LineBasicMaterial({ color: colour, clippingPlanes: clip }));
      const one = new Group();
      one.add(surface, edge);
      this.cfm.add(one);
    });
    this.render();
  }

  setCfm(on: boolean[]) {
    this.cfm.children.forEach((g, i) => { g.visible = on[i] ?? true; });
    this.render();
  }

  // --- the aftershocks ------------------------------------------------------
  private events: Event[] = [];
  private inst: InstancedMesh | null = null;

  addQuakes(events: Event[]) {
    this.events = events;
    const geo = new IcosahedronGeometry(1, 2);
    const mat = new MeshStandardMaterial({ roughness: 0.6, metalness: 0 });
    const inst = new InstancedMesh(geo, mat, events.length);
    const m = new Matrix4();
    events.forEach((e, i) => {
      const r = 0.06 * 2 ** (0.85 * (e.mag - 1));
      m.makeScale(r, r, r).setPosition(e.x, e.y, e.z);
      inst.setMatrixAt(i, m);
    });
    this.inst = inst;
    this.quakes.add(inst);
  }

  colourQuakes(by: Colour, model: Model) {
    if (!this.inst) return;
    const tmax = Math.max(...this.events.map((e) => e.t_h), 1e-6);
    this.events.forEach((e, i) => {
      const v = model === "layers" ? e.dcfs : e.dcfs_h;
      const c = by === "sign" ? new Color(v > 0 ? POS : NEG) : ramp(e.t_h / tmax);
      this.inst!.setColorAt(i, c);
    });
    this.inst.instanceColor!.needsUpdate = true;
    this.render();
  }

  // --- the shells -----------------------------------------------------------
  private cache = new Map<string, Promise<BufferGeometry>>();
  private seq = 0;

  private geometry(s: Shell, base: string): Promise<BufferGeometry> {
    let p = this.cache.get(s.file);
    if (!p) {
      p = bin(base + s.file).then((buf) => {
        const { V, T } = meshOf(buf, s.vertices, s.triangles);
        const g = new BufferGeometry();
        g.setAttribute("position", new BufferAttribute(V, 3));
        g.setIndex(new BufferAttribute(T, 1));
        g.computeVertexNormals();
        return g;
      });
      p.catch(() => this.cache.delete(s.file));     // a failed fetch is tried again next time
      this.cache.set(s.file, p);
    }
    return p;
  }

  /** Show exactly these shells. The latest call wins: one overtaken while its
   * fetches were in flight drops out instead of adding to the newer answer. */
  async showShells(list: Shell[], base: string, scalar: Scalar): Promise<boolean> {
    const mine = ++this.seq;
    const geos = await Promise.all(list.map((s) => this.geometry(s, base)));
    if (mine !== this.seq) return false;
    for (const o of this.shells.children) ((o as Mesh).material as MeshStandardMaterial).dispose();
    this.shells.clear();
    const ladder = this.man.levels[SCALAR_KEY[scalar]];
    list.forEach((s, i) => {
      const rung = Math.max(0, ladder.indexOf(Math.abs(s.level_MPa)));
      const colour = scalar === "vm" ? PURPLE[rung] : s.level_MPa > 0 ? WARM[rung] : COOL[rung];
      const opaque = OPACITY[rung] > 0.7;
      const m = new MeshStandardMaterial({
        color: colour, transparent: !opaque, opacity: OPACITY[rung], side: DoubleSide,
        depthWrite: opaque, roughness: 0.55, metalness: 0.0, clippingPlanes: [this.cut],
      });
      const mesh = new Mesh(geos[i], m);
      mesh.renderOrder = 2 + (3 - rung);       // outer (transparent) rungs last
      this.shells.add(mesh);
    });
    this.render();
    return true;
  }

  /** The vertical cut across strike, ``c`` km along strike from the hypocentre. */
  setCut(c: number) {
    this.cut.constant = c + this.strike.dot(this.hypo);
    this.render();
  }

  // --- camera ---------------------------------------------------------------
  preset(name: Preset) {
    const n = new Vector3(...(this.man.receiver.normal as [number, number, number]));
    const strike = new Vector3(-n.y, n.x, 0).normalize();
    const cross = new Vector3().crossVectors(new Vector3(0, 0, 1), strike);
    this.dir = ({ oblique: new Vector3(1.0, -1.35, 0.85), strike, cross, top: new Vector3(0, -0.0001, 1) })[name]
      .clone().normalize();
    this.fit();
  }

  fit(pad = 1.06) {
    const box = this.box, dir = this.dir, camera = this.camera;
    const c = box.getCenter(new Vector3());
    const right = new Vector3().crossVectors(new Vector3(0, 0, 1), dir);
    if (right.lengthSq() < 1e-9) right.set(1, 0, 0);
    right.normalize();
    const up = new Vector3().crossVectors(dir, right).normalize();
    const vt = Math.tan((camera.fov * Math.PI) / 360);
    const ht = vt * Math.max(camera.aspect, 1e-6);
    let d = 0, r = 0;
    for (const sx of [box.min.x, box.max.x]) for (const sy of [box.min.y, box.max.y]) for (const sz of [box.min.z, box.max.z]) {
      const v = new Vector3(sx, sy, sz).sub(c);
      r = Math.max(r, v.length());
      d = Math.max(d, v.dot(dir) + Math.abs(v.dot(up)) / vt, v.dot(dir) + Math.abs(v.dot(right)) / ht);
    }
    d *= pad;
    camera.position.copy(c).addScaledVector(dir, d);
    this.controls.target.copy(c);
    camera.near = Math.max(0.01, d - 3 * r);
    camera.far = d + 3 * r;
    camera.updateProjectionMatrix();
    this.controls.update();
    this.render();
  }

  resize() {
    const w = Math.max(1, this.el.clientWidth), h = Math.max(1, this.el.clientHeight);
    const dpr = Math.min(devicePixelRatio || 1, 2);
    if (w === this.w && h === this.h && dpr === this.dpr) return;
    this.w = w; this.h = h; this.dpr = dpr;
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(w, h, false);          // the stylesheet sizes the canvas
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.fit();
  }

  private start() {
    const tick = () => {
      this.raf = requestAnimationFrame(tick);
      if (this.controls.update()) this.render();
    };
    this.controls.addEventListener("start", () => { if (!this.raf) tick(); });
    this.controls.addEventListener("end", () => { cancelAnimationFrame(this.raf); this.raf = 0; this.render(); });
  }

  render() { this.renderer.render(this.scene, this.camera); }
}

// --- the controls -----------------------------------------------------------

interface State { plane: Nodal; model: Model; scalar: Scalar; levels: number; cut: number; view: Preset; colour: Colour; layers: boolean;
                 faults: boolean[]; }

function readState(half: number): State {
  const q = new URLSearchParams(location.search);
  const one = <T extends string>(k: string, ok: readonly T[], d: T): T => (ok as readonly string[]).includes(q.get(k) ?? "") ? q.get(k) as T : d;
  const num = (k: string, lo: number, hi: number, d: number) => {
    const v = Number(q.get(k));
    return q.has(k) && Number.isFinite(v) ? Math.min(Math.max(v, lo), hi) : d;
  };
  return {
    plane: one("plane", ["a", "b"] as const, "a"),
    model: one("model", ["layers", "homog"] as const, "layers"),
    scalar: one("scalar", ["dcfs", "vm"] as const, "dcfs"),
    levels: Math.round(num("levels", 0, 3, 0)),
    cut: num("cut", -half, half, half),
    view: one("view", ["oblique", "strike", "cross", "top"] as const, "oblique"),
    colour: one("colour", ["sign", "time"] as const, "sign"),
    layers: q.get("layers") !== "0",
    // one digit per CFM fault, nearest first; absent, every one is on
    faults: /^[01]+$/.test(q.get("faults") ?? "") ? [...q.get("faults")!].map((c) => c === "1") : [],
  };
}

function writeState(s: State, half: number) {
  const q = new URLSearchParams();
  if (s.plane !== "a") q.set("plane", s.plane);
  if (s.model !== "layers") q.set("model", s.model);
  if (s.scalar !== "dcfs") q.set("scalar", s.scalar);
  if (s.levels) q.set("levels", String(s.levels));
  if (s.cut < half) q.set("cut", s.cut.toFixed(1));
  if (s.view !== "oblique") q.set("view", s.view);
  if (s.colour !== "sign") q.set("colour", s.colour);
  if (!s.layers) q.set("layers", "0");
  if (s.faults.some((v) => !v)) q.set("faults", s.faults.map((v) => (v ? "1" : "0")).join(""));
  const qs = q.toString();
  history.replaceState(null, "", location.pathname + (qs ? `?${qs}` : "") + location.hash);
}

/** Everything one rupture plane's page needs, fetched once and kept. */
interface Bundle { man: Manifest; fault: ArrayBuffer; layers: ArrayBuffer; quakes: Event[]; coast: number[][][]; }

/** The page around the viewer follows the plane too: each figure with a
 * ``data-src-<plane>`` shows that plane's image, and each ``[data-plane]``
 * element is shown only for its own plane. */
function pagePlane(plane: Nodal) {
  for (const img of document.querySelectorAll<HTMLImageElement>("img[data-src-a]")) {
    const src = img.getAttribute(`data-src-${plane}`);
    if (src && img.getAttribute("src") !== src) img.setAttribute("src", src);
  }
  for (const el of document.querySelectorAll<HTMLElement>("[data-plane]")) {
    el.hidden = el.dataset.plane !== plane;
  }
}

export async function startQuake(root: HTMLElement, baseUrl: string) {
  const status = root.querySelector<HTMLElement>("[data-status]")!;
  const legend = root.querySelector<HTMLElement>("[data-legend]");
  const data = baseUrl.replace(/\/?$/, "/") + "data/mb/";
  const dir = (p: Nodal) => `${data}${p}/`;

  const bundles = new Map<Nodal, Promise<Bundle>>();
  const bundle = (p: Nodal): Promise<Bundle> => {
    let b = bundles.get(p);
    if (!b) {
      b = (async () => {
        const r = await fetch(dir(p) + "manifest.json");
        if (!r.ok) throw new Error(`its data is not there yet (${r.status})`);
        const man: Manifest = await r.json();
        const f = man.files;
        const [fault, layers, quakes, coast] = await Promise.all([
          bin(dir(p) + f.fault.file), bin(dir(p) + f.layers.file),
          fetch(dir(p) + f.aftershocks.file).then((r) => r.json()),
          fetch(dir(p) + f.coast.file).then((r) => r.json()),
        ]);
        return { man, fault, layers, quakes: (quakes as { events: Event[] }).events, coast: coast as number[][][] };
      })();
      b.catch(() => bundles.delete(p));           // a plane that failed is tried again next time
      bundles.set(p, b);
    }
    return b;
  };

  // the plane comes first: it says where everything else is
  const first = (new URLSearchParams(location.search).get("plane") === "b" ? "b" : "a") as Nodal;
  pagePlane(first);
  let B: Bundle;
  try {
    B = await bundle(first);
  } catch (e) {
    status.textContent = `Could not load plane ${first.toUpperCase()}: ${e}`;
    return;
  }
  let man = B.man;
  const half = man.view_half_km;
  const st = readState(half);
  st.plane = first;
  const view = new QuakeScene(root.querySelector<HTMLElement>("[data-canvas]")!, man);
  view.addCoast(B.coast);

  // the CFM faults: one file for both planes; the page works without them
  let cfm: CfmManifest | null = null;
  const faultsWrap = root.querySelector<HTMLElement>(`[data-ctl="faults"]`);
  void (async () => {
    try {
      const r = await fetch(data + "cfm/faults.json");
      if (!r.ok) throw new Error(String(r.status));
      const cm: CfmManifest = await r.json();
      const buf = await bin(data + "cfm/" + cm.file.file);
      cfm = cm;
      st.faults = cm.faults.map((_, i) => st.faults[i] ?? true);
      view.addCfm(cm, buf);
      view.setCfm(st.faults);
      if (faultsWrap) faultWidgets(faultsWrap, cm);
      describe();
    } catch (e) {
      if (faultsWrap) faultsWrap.append(` could not be loaded (${e})`);
    }
  })();
  function faultWidgets(wrap: HTMLElement, cm: CfmManifest) {
    const boxes = cm.faults.map((f, i) => {
      const lab = document.createElement("label");
      lab.className = "flt";
      lab.title = `CFM 7.0 ${f.object}: ${f.distance_km.toFixed(1)} km from the hypocentre at its nearest, ` +
        `${Math.max(f.depth_km[0], 0).toFixed(1)}–${f.depth_km[1].toFixed(1)} km deep`;
      const b = document.createElement("input");
      b.type = "checkbox"; b.checked = st.faults[i];
      b.addEventListener("change", () => { st.faults[i] = b.checked; changed(); });
      const sw = document.createElement("span");
      sw.className = "sw"; sw.style.background = hex(FAULT_COLOUR[i % FAULT_COLOUR.length]);
      const name = document.createElement("span");
      name.textContent = f.name;
      const d = document.createElement("span");
      d.className = "dist"; d.textContent = `${f.distance_km.toFixed(1)} km`;
      lab.append(b, sw, name, d);
      wrap.appendChild(lab);
      return b;
    });
    const btns = document.createElement("span");
    btns.className = "btns";
    for (const [text, on] of [["all", true], ["none", false]] as [string, boolean][]) {
      const b = document.createElement("button");
      b.type = "button"; b.className = "ghost"; b.textContent = text;
      b.addEventListener("click", () => { st.faults = st.faults.map(() => on); boxes.forEach((x) => { x.checked = on; }); changed(); });
      btns.appendChild(b);
    }
    wrap.appendChild(btns);
    function changed() { view.setCfm(st.faults); describe(); writeState(st, half); }
  }

  // --- widgets
  const sel = <T extends string>(name: string, opts: [T, string][], value: T, on: (v: T) => void) => {
    const wrap = root.querySelector<HTMLElement>(`[data-ctl="${name}"]`);
    if (!wrap) return null;
    const s = document.createElement("select");
    for (const [v, label] of opts) {
      const o = document.createElement("option");
      o.value = v; o.textContent = label; o.selected = v === value;
      s.appendChild(o);
    }
    s.addEventListener("change", () => on(s.value as T));
    wrap.appendChild(s);
    return s;
  };
  const levelSelect = () => {
    const wrap = root.querySelector<HTMLElement>(`[data-ctl="levels"]`);
    if (!wrap) return;
    wrap.querySelector("select")?.remove();
    const ladder = man.levels[SCALAR_KEY[st.scalar]];
    const s = document.createElement("select");
    ladder.forEach((v, k) => {
      const o = document.createElement("option");
      o.value = String(k);
      o.textContent = k === 0 ? `all four, from ${v} MPa` : k === ladder.length - 1 ? `only ${v} MPa` : `from ${v} MPa`;
      o.selected = k === st.levels;
      s.appendChild(o);
    });
    s.addEventListener("change", () => { st.levels = Number(s.value); void refresh(); });
    wrap.appendChild(s);
  };

  const planeSel = sel<Nodal>("plane", [["a", PLANE_LABEL.a], ["b", PLANE_LABEL.b]], st.plane,
    (v) => { void setPlane(v); });
  sel<Model>("model", [["layers", MODEL_LABEL.layers], ["homog", MODEL_LABEL.homog]], st.model,
    (v) => { st.model = v; view.colourQuakes(st.colour, st.model); void refresh(); });
  sel<Scalar>("scalar", [["dcfs", "ΔCFS, mainshock-parallel"], ["vm", "von Mises"]], st.scalar,
    (v) => { st.scalar = v; levelSelect(); void refresh(); });
  levelSelect();
  sel<Colour>("colour", [["sign", "ΔCFS sign"], ["time", "time"]], st.colour,
    (v) => { st.colour = v; view.colourQuakes(st.colour, st.model); describe(); writeState(st, half); });

  const layersWrap = root.querySelector<HTMLElement>(`[data-ctl="layers"]`);
  if (layersWrap) {
    const b = document.createElement("input");
    b.type = "checkbox"; b.checked = st.layers;
    b.addEventListener("change", () => { st.layers = b.checked; view.setLayers(st.layers); describe(); writeState(st, half); });
    layersWrap.appendChild(b);
  }

  const cutWrap = root.querySelector<HTMLElement>(`[data-ctl="cut"]`);
  if (cutWrap) {
    const r = document.createElement("input");
    r.type = "range"; r.min = String(-half); r.max = String(half); r.step = "0.1"; r.value = String(st.cut);
    const val = document.createElement("span"); val.className = "val";
    const show = () => { val.textContent = st.cut >= half ? "none" : `${st.cut.toFixed(1)} km`; };
    r.addEventListener("input", () => { st.cut = Number(r.value); view.setCut(st.cut); show(); writeState(st, half); });
    cutWrap.append(r, val);
    show();
  }

  const viewWrap = root.querySelector<HTMLElement>(`[data-ctl="view"]`);
  if (viewWrap) {
    for (const p of ["oblique", "strike", "cross", "top"] as Preset[]) {
      const b = document.createElement("button");
      b.type = "button"; b.className = "ghost"; b.textContent = p;
      b.addEventListener("click", () => { st.view = p; view.preset(p); writeState(st, half); });
      viewWrap.appendChild(b);
    }
  }

  function cfmText() {
    if (!cfm) return "";
    const on = cfm.faults.filter((_, i) => st.faults[i]);
    if (!on.length) return "";
    return on.length === cfm.faults.length
      ? `; the ${on.length} CFM 7.0 faults nearest the hypocentre, each in its colour`
      : `; of the ${cfm.faults.length} CFM 7.0 faults nearest the hypocentre, ${on.map((f) => f.name).join(", ")}`;
  }

  function describe() {
    if (!legend) return;
    const ladder = man.levels[SCALAR_KEY[st.scalar]].slice(st.levels);
    const shells = st.scalar === "dcfs"
      ? `ΔCFS on planes parallel to the rupture (friction ${man.receiver.friction}) at ±${ladder.join(", ±")} MPa, increase orange, decrease blue`
      : `von Mises stress change at ${ladder.join(", ")} MPa`;
    const quakes = st.colour === "sign"
      ? "aftershocks orange where ΔCFS > 0 and blue where < 0 in this model"
      : "aftershocks coloured by time, purple first to yellow last";
    legend.textContent = `Rupture on ${PLANE_SHORT[st.plane]}, ${MODEL_LABEL[st.model]}: ${shells}; the rupture shaded by slip, ` +
      `pale grey none to red-brown ${man.files.fault.slip_max_m.toFixed(2)} m, its hypocentre black; ` +
      `${quakes}, sized by magnitude` + (st.layers ? "; the interfaces translucent" : "") + cfmText() +
      `; the box ${2 * half} km across and ${DEPTH_KM} km deep, the coastline on its top.`;
  }

  async function refresh() {
    const ladder = man.levels[SCALAR_KEY[st.scalar]];
    const want = man.shells.filter((s) => s.model === st.model && s.scalar === SCALAR_KEY[st.scalar]
      && ladder.indexOf(Math.abs(s.level_MPa)) >= st.levels);
    status.textContent = "loading…";
    writeState(st, half);
    try {
      const done = await view.showShells(want, dir(st.plane), st.scalar);
      if (!done) return;
      const n = want.reduce((a, s) => a + s.triangles, 0);
      status.textContent = `plane ${st.plane.toUpperCase()}, ${MODEL_LABEL[st.model]} — ${SCALAR_LABEL[st.scalar]}, ` +
        `${want.length} shells, ${n.toLocaleString("en-US")} triangles`;
      describe();
    } catch (e) {
      status.textContent = `Could not load the shells: ${e}`;
    }
  }

  /** Show one rupture plane: its rupture, interfaces, aftershocks and shells,
   * the cut and the presets turned to its strike, the page's figures its own.
   * The latest call wins. */
  let planeSeq = 0;
  async function setPlane(p: Nodal) {
    const mine = ++planeSeq;
    status.textContent = `loading plane ${p.toUpperCase()}…`;
    let b: Bundle;
    try {
      b = await bundle(p);
    } catch (e) {
      if (mine !== planeSeq) return;
      status.textContent = `Could not load plane ${p.toUpperCase()}: ${e}`;
      if (planeSel) planeSel.value = st.plane;    // stay on the plane that is shown
      return;
    }
    if (mine !== planeSeq) return;
    st.plane = p; man = b.man;
    view.setManifest(man);
    view.addFault(b.fault);
    view.addLayers(b.layers);
    view.addQuakes(b.quakes);
    view.colourQuakes(st.colour, st.model);
    view.setLayers(st.layers);
    view.setCut(st.cut);
    view.preset(st.view);
    pagePlane(p);
    describe();
    await refresh();
  }

  await setPlane(st.plane);
}
