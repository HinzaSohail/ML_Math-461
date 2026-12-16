export interface SpringCameraState {
  az: number;
  el: number;
  zoom: number;
  targetAz: number;
  targetEl: number;
  targetZoom: number;
  vaz: number;
  vel: number;
  vzoom: number;
  isDragging: boolean;
  dragVaz: number;
  dragVel: number;
  lastPointerTs: number;
  minEl: number;
  maxEl: number;
  minZoom: number;
  maxZoom: number;
}

export interface SpringCameraOptions {
  az: number;
  el: number;
  zoom?: number;
  minEl?: number;
  maxEl?: number;
  minZoom?: number;
  maxZoom?: number;
}

export function createSpringCamera(opts: SpringCameraOptions): SpringCameraState {
  const zoom = opts.zoom ?? 1.0;
  return {
    az: opts.az,
    el: opts.el,
    zoom,
    targetAz: opts.az,
    targetEl: opts.el,
    targetZoom: zoom,
    vaz: 0,
    vel: 0,
    vzoom: 0,
    isDragging: false,
    dragVaz: 0,
    dragVel: 0,
    lastPointerTs: 0,
    minEl: opts.minEl ?? 0.08,
    maxEl: opts.maxEl ?? 1.52,
    minZoom: opts.minZoom ?? 0.55,
    maxZoom: opts.maxZoom ?? 2.2
  };
}

function stepAxis(
  pos: number,
  vel: number,
  target: number,
  stiffness: number,
  damping: number,
  dt: number
): [number, number] {
  // Two substeps for unconditional stability across variable refresh rates
  const subDt = dt * 0.5;
  let p = pos;
  let v = vel;
  for (let i = 0; i < 2; i++) {
    const force = (target - p) * stiffness - v * damping;
    v += force * subDt;
    p += v * subDt;
  }
  if (Math.abs(target - p) < 1e-4 && Math.abs(v) < 1e-4) {
    return [target, 0];
  }
  return [p, v];
}

export function stepSpringCamera(
  cam: SpringCameraState,
  dtRaw: number,
  autoRotateSpeed = 0
): void {
  const dt = Math.max(0.004, Math.min(0.033, dtRaw));

  if (autoRotateSpeed !== 0 && !cam.isDragging) {
    cam.targetAz += autoRotateSpeed * dt;
  }

  // Faster snap while dragging, plush spring-damped glide on release or preset change
  const stiffness = cam.isDragging ? 220 : 108;
  const damping = cam.isDragging ? 27 : 18.2;

  const [nextAz, nextVaz] = stepAxis(cam.az, cam.vaz, cam.targetAz, stiffness, damping, dt);
  const [nextEl, nextVel] = stepAxis(cam.el, cam.vel, cam.targetEl, stiffness, damping, dt);
  const [nextZoom, nextVzoom] = stepAxis(cam.zoom, cam.vzoom, cam.targetZoom, 130, 20.5, dt);

  cam.az = nextAz;
  cam.vaz = nextVaz;
  cam.el = Math.max(cam.minEl, Math.min(cam.maxEl, nextEl));
  cam.vel = nextVel;
  cam.zoom = Math.max(cam.minZoom, Math.min(cam.maxZoom, nextZoom));
  cam.vzoom = nextVzoom;

  // Decay drag velocity if pointer pauses while held down
  if (cam.isDragging && performance.now() - cam.lastPointerTs > 45) {
    cam.dragVaz *= 0.65;
    cam.dragVel *= 0.65;
  }
}

export function beginCameraDrag(cam: SpringCameraState): void {
  cam.isDragging = true;
  cam.dragVaz = 0;
  cam.dragVel = 0;
  cam.lastPointerTs = performance.now();
}

export function moveCameraDrag(
  cam: SpringCameraState,
  dx: number,
  dy: number,
  sensitivity = 0.0095
): void {
  const now = performance.now();
  const elapsed = Math.max(0.006, Math.min(0.05, (now - cam.lastPointerTs) / 1000));
  const dAz = dx * sensitivity;
  const dEl = dy * sensitivity;

  cam.targetAz += dAz;
  cam.targetEl = Math.max(cam.minEl, Math.min(cam.maxEl, cam.targetEl + dEl));

  // Low-pass filtered angular velocity for flick inertia on release
  cam.dragVaz = cam.dragVaz * 0.45 + (dAz / elapsed) * 0.55;
  cam.dragVel = cam.dragVel * 0.45 + (dEl / elapsed) * 0.55;
  cam.lastPointerTs = now;
}

export function endCameraDrag(cam: SpringCameraState): void {
  if (!cam.isDragging) return;
  cam.isDragging = false;

  // Apply bounded throw inertia to target + initial spring velocity
  const cappedVaz = Math.max(-7, Math.min(7, cam.dragVaz));
  const cappedVel = Math.max(-5, Math.min(5, cam.dragVel));
  if (Math.hypot(cappedVaz, cappedVel) > 0.25) {
    cam.targetAz += cappedVaz * 0.14;
    cam.targetEl = Math.max(cam.minEl, Math.min(cam.maxEl, cam.targetEl + cappedVel * 0.11));
    cam.vaz += cappedVaz * 0.35;
    cam.vel += cappedVel * 0.35;
  }
  cam.dragVaz = 0;
  cam.dragVel = 0;
}

export function setCameraTarget(
  cam: SpringCameraState,
  next: Partial<{ az: number; el: number; zoom: number }>
): void {
  if (next.az !== undefined) cam.targetAz = next.az;
  if (next.el !== undefined) cam.targetEl = Math.max(cam.minEl, Math.min(cam.maxEl, next.el));
  if (next.zoom !== undefined) cam.targetZoom = Math.max(cam.minZoom, Math.min(cam.maxZoom, next.zoom));
}
