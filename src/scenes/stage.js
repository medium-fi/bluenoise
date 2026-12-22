import * as THREE from 'three/webgpu';

// One renderer per studio. Scene factories only own their geometry and lights.
export function releaseScene(model) {
  if (!model) return;
  const objects = new Set();
  model.scene.traverse((o) => {
    if (o.geometry) objects.add(o.geometry);
    if (o.shadow) objects.add(o.shadow);
    if (o.skeleton) objects.add(o.skeleton);
    if (o.material)
      for (const m of [o.material].flat()) {
        objects.add(m);
        for (const value of Object.values(m)) if (value?.isTexture) objects.add(value);
      }
  });
  if (model.scene.environment) objects.add(model.scene.environment);
  for (const resource of objects) resource.dispose?.();
  model.dispose?.();
}

export class Stage {
  static async create() {
    const renderer = new THREE.WebGPURenderer({ antialias: true, alpha: false });
    renderer.setPixelRatio(1);
    renderer.setSize(768, 576, false);
    renderer.toneMapping = THREE.NoToneMapping;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    await renderer.init();
    return new Stage(renderer);
  }
  constructor(renderer) {
    this.renderer = renderer;
    this.canvas = renderer.domElement;
    this.lastTime = NaN;
  }
  async set(factory, progress) {
    const model = await factory(progress);
    const { toneMapping, toneMappingExposure } = this.renderer;
    try {
      await progress?.(1);
      this.renderer.toneMapping = model.toneMapping ?? THREE.NoToneMapping;
      this.renderer.toneMappingExposure = model.exposure ?? 1;
      model.update(0);
      await this.renderer.compileAsync(model.scene, model.camera);
    } catch (err) {
      Object.assign(this.renderer, { toneMapping, toneMappingExposure });
      releaseScene(model);
      throw err;
    }
    releaseScene(this.model);
    this.userCamera = null;
    this.model = model;
    this.lastTime = NaN;
  }
  // Offset a copy of the artist's camera in its own coordinate frame.
  // Authored animation never accumulates the user's rotations.
  framedCamera([yaw, pitch, zoom, x, y, z]) {
    const source = this.model.camera;
    const camera = (this.userCamera ??= source.clone());
    camera.copy(source);
    const distance = this.model.focusDistance ?? source.position.length();
    const width = source.isOrthographicCamera
      ? (source.right - source.left) / source.zoom
      : (2 * distance * Math.tan((source.fov * Math.PI) / 360) * source.aspect) / source.zoom;
    const center = new THREE.Vector3(width * x, width * y, width * z - distance)
      .applyQuaternion(source.quaternion)
      .add(source.position);
    const turn = new THREE.Quaternion().setFromEuler(new THREE.Euler(-pitch, yaw, 0, 'YXZ'));
    camera.quaternion.multiply(turn);
    camera.position.set(0, 0, distance).applyQuaternion(camera.quaternion).add(center);
    camera.zoom = source.zoom * zoom;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    return camera;
  }
  render(time, width, height, framing) {
    const resized = this.canvas.width !== width || this.canvas.height !== height;
    if (resized) this.renderer.setSize(width, height, false);
    if (time !== this.lastTime || resized) this.model.update(time);
    const camera =
      framing && framing.some((v, i) => v !== (i === 2 ? 1 : 0))
        ? this.framedCamera(framing)
        : this.model.camera;
    this.renderer.render(this.model.scene, camera);
    this.lastTime = time;
    return this.canvas;
  }
  dispose() {
    releaseScene(this.model);
    this.model = null;
    this.renderer.dispose();
  }
}
