// The JPEG contains the left eye followed by the right eye. Draw each half into
// the matching XR viewport, correcting head rotation since the render request.
const vertex = `
  attribute vec2 corner;
  uniform vec4 currentLens;
  uniform mat4 currentPose, previousView, previousProjection;
  varying vec4 projected;
  void main() {
    vec3 ray = vec3((corner + currentLens.zw) / currentLens.xy, -1.);
    projected = previousProjection * vec4(mat3(previousView) * mat3(currentPose) * ray, 0.);
    gl_Position = vec4(corner, 0., 1.);
  }`
const fragment = `
  precision highp float;
  uniform sampler2D stereo;
  uniform float eyeOffset;
  varying vec4 projected;
  void main() {
    vec2 uv = .5 + .5 * projected.xy / projected.w;
    if (projected.w <= 0. || any(lessThan(uv, vec2(0.))) || any(greaterThan(uv, vec2(1.))))
      gl_FragColor = vec4(0., 0., 0., 1.);
    else
      gl_FragColor = texture2D(stereo, vec2(eyeOffset + uv.x * .5, 1. - uv.y));
  }`

export function stereoDisplay(gl) {
  const program = gl.createProgram()
  for (const [kind, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(kind)
    gl.shaderSource(shader, source)
    gl.compileShader(shader)
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader))
    gl.attachShader(program, shader)
    gl.deleteShader(shader)
  }
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program))
  gl.useProgram(program)
  const uniforms = Object.fromEntries(['currentLens', 'currentPose', 'previousView', 'previousProjection', 'eyeOffset']
    .map(name => [name, gl.getUniformLocation(program, name)]))
  const buffer = gl.createBuffer()
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer)
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW)
  const corner = gl.getAttribLocation(program, 'corner')
  gl.enableVertexAttribArray(corner)
  gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0)
  const texture = gl.createTexture()
  gl.bindTexture(gl.TEXTURE_2D, texture)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
  let renderedViews
  return {
    upload(bitmap, views) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, bitmap)
      renderedViews = views
    },
    draw(layer, views) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer)
      gl.clear(gl.COLOR_BUFFER_BIT)
      if (!renderedViews) return
      for (const [i, view] of views.entries()) {
        const { x, y, width, height } = layer.getViewport(view)
        gl.viewport(x, y, width, height)
        const projection = view.projectionMatrix
        gl.uniform4f(uniforms.currentLens, projection[0], projection[5], projection[8], projection[9])
        gl.uniformMatrix4fv(uniforms.currentPose, false, view.transform.matrix)
        gl.uniformMatrix4fv(uniforms.previousView, false, renderedViews[i].inverse)
        gl.uniformMatrix4fv(uniforms.previousProjection, false, renderedViews[i].projection)
        gl.uniform1f(uniforms.eyeOffset, i * .5)
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)
      }
    },
    close() {
      gl.deleteTexture(texture)
      gl.deleteBuffer(buffer)
      gl.deleteProgram(program)
    },
  }
}
