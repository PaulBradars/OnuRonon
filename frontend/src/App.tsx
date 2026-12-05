import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { VRM, VRMLoaderPlugin } from '@pixiv/three-vrm'
import './viewer.css'

type Frame = [number, number, number, number] | null
type Motion = { format: string; times: number[]; tracks: Record<string, Frame[]>; positions?: Record<string, [number, number, number][]> }
type Side = 'left' | 'right'
type ArmTarget = [[number, number, number], [number, number, number], [number, number, number]] | null
type Debug = { times: number[]; arms: Record<Side, ArmTarget[]>; hand_orientation_valid?: Record<Side, boolean[]> | null; finger_shape_valid?: Record<Side, boolean[]> | null }
type Quality = { frames: number; leftWristRate: number; rightWristRate: number; leftFingerRate: number; rightFingerRate: number; leftJumps: number; rightJumps: number; leftV5Jumps?: number; rightV5Jumps?: number; leftRepairedFrames?: number; rightRepairedFrames?: number; reviewFlag: boolean }
type Viewer = { vrm: VRM; motion: Motion; rest: Map<string, THREE.Quaternion>; camera: THREE.PerspectiveCamera; controls: OrbitControls }
type IKError = { side: Side; elbowCm: number; wristCm: number }

const sides: Side[] = ['left', 'right']
const comparable = new Set(['LOVE/video01', 'LAUGH/video01', 'SLOW/video01', 'GUM/video01', 'TRAVEL/video01'])
const params = new URLSearchParams(window.location.search)
const requested = params.get('preview')
const initialRecording = requested && /^[A-Za-z0-9_-]+\/[A-Za-z0-9_-]+$/.test(requested) ? requested : 'LOVE/video01'

function nearest(times: number[], seconds: number): number {
  if (!times.length) return 0
  let low = 0, high = times.length - 1
  while (low < high) {
    const mid = Math.floor((low + high) / 2)
    if (times[mid] < seconds) low = mid + 1
    else high = mid
  }
  return low > 0 && Math.abs(times[low - 1] - seconds) < Math.abs(times[low] - seconds) ? low - 1 : low
}

function getJson<T>(url: string): Promise<T> {
  return fetch(url).then((response) => {
    if (!response.ok) throw new Error(`${url} returned ${response.status}`)
    return response.json() as Promise<T>
  })
}

function fillTrackGaps(motion: Motion): Motion {
  const tracks: Record<string, Frame[]> = {}
  for (const [name, frames] of Object.entries(motion.tracks)) {
    const filled = frames.map((frame) => frame ? [...frame] as [number, number, number, number] : null)
    const first = filled.findIndex((frame) => frame !== null)
    if (first < 0) { tracks[name] = filled; continue }
    for (let i = 0; i < first; i++) filled[i] = filled[first]
    let previous = first
    for (let i = first + 1; i < filled.length; i++) {
      if (!filled[i]) continue
      const gap = i - previous - 1
      if (gap > 0) {
        const from = new THREE.Quaternion().fromArray(filled[previous]!)
        const to = new THREE.Quaternion().fromArray(filled[i]!)
        const blendStart = gap <= 6 ? previous : Math.max(previous, i - 6)
        for (let j = previous + 1; j < i; j++) {
          const fraction = j <= blendStart ? 0 : (j - blendStart) / (i - blendStart)
          filled[j] = from.clone().slerp(to, fraction).toArray() as [number, number, number, number]
        }
      }
      previous = i
    }
    for (let i = previous + 1; i < filled.length; i++) filled[i] = filled[previous]
    tracks[name] = filled
  }
  return { ...motion, tracks }
}

function App() {
  const [recordings, setRecordings] = useState<string[]>([])
  const [quality, setQuality] = useState<Record<string, Quality>>({})
  const [recording, setRecording] = useState(initialRecording)
  const [variant, setVariant] = useState<'3' | '4' | '5' | '6' | '7' | '8'>(params.get('hands') === '8' ? '8' : params.get('hands') === '7' ? '7' : params.get('hands') === '6' ? '6' : params.get('hands') === '3' ? '3' : params.get('hands') === '4' ? '4' : '5')
  const [exmrAvailable, setExmrAvailable] = useState(false)
  const [downloadAvailable, setDownloadAvailable] = useState(false)
  const [avatarOnlyAvailable, setAvatarOnlyAvailable] = useState(false)
  const [search, setSearch] = useState('')
  const [reviewOnly, setReviewOnly] = useState(false)
  const [status, setStatus] = useState('Loading viewer…')
  const [ready, setReady] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [time, setTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [speed, setSpeed] = useState(1)
  const [debug, setDebug] = useState<Debug | null>(null)
  const [ikErrors, setIkErrors] = useState<IKError[]>([])
  const hostRef = useRef<HTMLDivElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const viewerRef = useRef<Viewer | null>(null)
  const playbackRef = useRef({ playing: false, time: 0, lastTick: 0 })
  const speedRef = useRef(speed)
  useEffect(() => { speedRef.current = speed }, [speed])

  const folder = variant === '8' ? 'previews_exmr_avatar_only_v8' : variant === '7' ? 'previews_exmr_download_v7' : variant === '6' ? 'previews_exmr_v6' : variant === '3' ? 'previews_torso_frame_v3' : variant === '4' ? 'previews_image_aligned_v4' : 'previews_stabilized_v5'
  const base = `/${folder}/${recording}`
  const selectedQuality = quality[recording]
  const filtered = useMemo(() => recordings.filter((name) =>
    name.toLowerCase().includes(search.trim().toLowerCase()) && (!reviewOnly || quality[name]?.reviewFlag)),
  [recordings, search, reviewOnly, quality])
  const visible = filtered.length > 150 && filtered.indexOf(recording) >= 150
    ? [recording, ...filtered.slice(0, 149)] : filtered.slice(0, 150)
  const recordingIndex = recordings.indexOf(recording)
  const frameIndex = debug ? nearest(debug.times, time) : 0

  useEffect(() => {
    Promise.all([
      getJson<string[]>('/previews_stabilized_v5/index.json'),
      getJson<Record<string, Quality>>('/previews_stabilized_v5/quality.json'),
    ]).then(([names, reports]) => {
      setRecordings(names)
      setQuality(reports)
      setRecording((previous) => names.includes(previous) ? previous : names[0] ?? previous)
    }).catch((error: unknown) => setStatus(`Could not load dataset: ${String(error)}`))
  }, [])

  useEffect(() => {
    let cancelled = false
    fetch(`/previews_exmr_v6/${recording}/motion.json`, { method: 'HEAD' })
      .then((response) => { if (!cancelled) setExmrAvailable(response.ok && (response.headers.get('content-type')?.includes('application/json') ?? false)) })
      .catch(() => { if (!cancelled) setExmrAvailable(false) })
    fetch(`/previews_exmr_download_v7/${recording}/motion.json`, { method: 'HEAD' })
      .then((response) => { if (!cancelled) setDownloadAvailable(response.ok && (response.headers.get('content-type')?.includes('application/json') ?? false)) })
      .catch(() => { if (!cancelled) setDownloadAvailable(false) })
    fetch(`/previews_exmr_avatar_only_v8/${recording}/motion.json`, { method: 'HEAD' })
      .then((response) => { if (!cancelled) setAvatarOnlyAvailable(response.ok && (response.headers.get('content-type')?.includes('application/json') ?? false)) })
      .catch(() => { if (!cancelled) setAvatarOnlyAvailable(false) })
    return () => { cancelled = true }
  }, [recording])

  function applyFrame(seconds: number, syncVideo = false) {
    const viewer = viewerRef.current
    if (!viewer) return
    const { vrm, motion } = viewer
    const clamped = Math.max(0, Math.min(seconds, motion.times.at(-1) ?? 0))
    const next = motion.times.findIndex((value) => value >= clamped)
    const upper = next < 0 ? motion.times.length - 1 : next
    const lower = Math.max(0, upper - 1)
    const span = motion.times[upper] - motion.times[lower]
    const blend = span > 0 ? (clamped - motion.times[lower]) / span : 0
    for (const [name, frames] of Object.entries(motion.tracks)) {
      const bone = vrm.humanoid.getRawBoneNode(name as Parameters<typeof vrm.humanoid.getRawBoneNode>[0])
      if (!bone) continue
      const rest = viewer.rest.get(name)
      const from = frames[lower] ? new THREE.Quaternion().fromArray(frames[lower]!) : rest
      const to = frames[upper] ? new THREE.Quaternion().fromArray(frames[upper]!) : rest
      if (from && to) bone.quaternion.copy(from).slerp(to, blend)
    }
    for (const [name, frames] of Object.entries(motion.positions ?? {})) {
      const bone = vrm.humanoid.getRawBoneNode(name as Parameters<typeof vrm.humanoid.getRawBoneNode>[0])
      if (bone && frames[lower] && frames[upper]) {
        bone.position.fromArray(frames[lower]).lerp(new THREE.Vector3().fromArray(frames[upper]), blend)
      }
    }
    vrm.scene.updateMatrixWorld(true)
    playbackRef.current.time = clamped
    setTime(clamped)
    if (syncVideo && videoRef.current && Math.abs(videoRef.current.currentTime - clamped) > 0.025) videoRef.current.currentTime = clamped
  }

  useEffect(() => {
    const host = hostRef.current
    if (!host) return
    let disposed = false
    let animationId = 0
    setReady(false)
    setPlaying(false)
    setTime(0)
    setDuration(0)
    setDebug(null)
    setIkErrors([])
    setStatus(`Loading ${recording}…`)
    playbackRef.current = { playing: false, time: 0, lastTick: 0 }

    const scene = new THREE.Scene()
    scene.background = new THREE.Color('#151d28')
    const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100)
    camera.position.set(0, 1.35, 3.6)
    const renderer = new THREE.WebGLRenderer({ antialias: true })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.outputColorSpace = THREE.SRGBColorSpace
    host.appendChild(renderer.domElement)
    const controls = new OrbitControls(camera, renderer.domElement)
    controls.target.set(0, 1, 0)
    controls.enableDamping = true
    controls.update()
    scene.add(new THREE.HemisphereLight(0xffffff, 0x40536c, 2.5))
    const light = new THREE.DirectionalLight(0xffffff, 2.2)
    light.position.set(2, 4, 3)
    scene.add(light)
    const resize = () => {
      if (!host.clientWidth || !host.clientHeight) return
      renderer.setSize(host.clientWidth, host.clientHeight)
      camera.aspect = host.clientWidth / host.clientHeight
      camera.updateProjectionMatrix()
    }
    const observer = new ResizeObserver(resize)
    observer.observe(host)
    resize()

    const loader = new GLTFLoader()
    loader.register((parser) => new VRMLoaderPlugin(parser))
    Promise.all([loader.loadAsync('/avatar.vrm'), getJson<Motion>(`${base}/motion.json`), getJson<Debug>(`${base}/ik_debug.json`)]).then(([gltf, motion, data]) => {
      if (disposed) return
      const vrm = gltf.userData.vrm as VRM | undefined
      if (!vrm) throw new Error('Avatar file has no VRM model')
      if (motion.format !== 'vrm_raw_local_quaternions_v1' || !motion.times.length) throw new Error('Unsupported motion format')
      scene.add(vrm.scene)
      const rest = new Map<string, THREE.Quaternion>()
      for (const name of Object.keys(motion.tracks)) {
        const bone = vrm.humanoid.getRawBoneNode(name as Parameters<typeof vrm.humanoid.getRawBoneNode>[0])
        if (bone) rest.set(name, bone.quaternion.clone())
      }
      viewerRef.current = { vrm, motion: fillTrackGaps(motion), rest, camera, controls }
      setDebug(data)
      setDuration(motion.times.at(-1) ?? 0)
      applyFrame(0, true)
      setReady(true)
      setStatus('Ready to inspect')
    }).catch((error: unknown) => {
      if (!disposed) setStatus(`Could not load recording: ${error instanceof Error ? error.message : String(error)}`)
    })

    const animate = (timestamp: number) => {
      animationId = requestAnimationFrame(animate)
      const playback = playbackRef.current
      if (playback.playing && viewerRef.current) {
        const video = videoRef.current
        const elapsed = playback.lastTick ? (timestamp - playback.lastTick) / 1000 : 0
        const next = video && !video.paused && video.readyState >= 2 ? video.currentTime : playback.time + elapsed * speedRef.current
        const end = viewerRef.current.motion.times.at(-1) ?? 0
        applyFrame(Math.min(next, end))
        if (next >= end || video?.ended) {
          playback.playing = false
          video?.pause()
          setPlaying(false)
        }
      }
      playback.lastTick = timestamp
      controls.update()
      renderer.render(scene, camera)
    }
    animationId = requestAnimationFrame(animate)
    return () => {
      disposed = true
      cancelAnimationFrame(animationId)
      observer.disconnect()
      controls.dispose()
      renderer.dispose()
      renderer.domElement.remove()
      viewerRef.current?.vrm.scene.removeFromParent()
      viewerRef.current = null
    }
  }, [recording, variant, base])

  function pause() {
    playbackRef.current.playing = false
    videoRef.current?.pause()
    setPlaying(false)
  }
  function togglePlayback() {
    if (!ready || !viewerRef.current) return
    if (playbackRef.current.playing) return pause()
    if (playbackRef.current.time >= duration) applyFrame(0, true)
    playbackRef.current.playing = true
    playbackRef.current.lastTick = 0
    setPlaying(true)
    if (videoRef.current) {
      videoRef.current.playbackRate = speed
      void videoRef.current.play().catch(() => setStatus('Video playback unavailable; avatar playback continues'))
    }
  }
  function seek(seconds: number) { pause(); applyFrame(seconds, true) }
  function stepFrame(direction: -1 | 1) {
    const motion = viewerRef.current?.motion
    if (!motion) return
    const next = Math.max(0, Math.min(motion.times.length - 1, nearest(motion.times, time) + direction))
    seek(motion.times[next])
  }
  function chooseRecording(name: string) {
    if (name === recording && variant === '5') return
    pause()
    setRecording(name)
    setVariant('5')
    window.history.replaceState(null, '', `?preview=${encodeURIComponent(name)}&hands=5`)
  }
  function chooseVariant(next: '3' | '4' | '5' | '6' | '7' | '8') {
    pause()
    setVariant(next)
    window.history.replaceState(null, '', `?preview=${encodeURIComponent(recording)}&hands=${next}`)
  }
  function cameraView(view: 'front' | 'hands' | 'side') {
    const viewer = viewerRef.current
    if (!viewer) return
    if (view === 'hands') { viewer.camera.position.set(0, 1.4, 1.5); viewer.controls.target.set(0, 1.3, 0) }
    else if (view === 'side') { viewer.camera.position.set(2.8, 1.35, 0); viewer.controls.target.set(0, 1, 0) }
    else { viewer.camera.position.set(0, 1.35, 3.6); viewer.controls.target.set(0, 1, 0) }
    viewer.controls.update()
  }
  function measureIK() {
    const viewer = viewerRef.current
    if (!viewer || !debug) return
    viewer.vrm.scene.updateMatrixWorld(true)
    const index = nearest(debug.times, time)
    const errors: IKError[] = []
    for (const side of sides) {
      const target = debug.arms[side]?.[index]
      const elbow = viewer.vrm.humanoid.getRawBoneNode(`${side}LowerArm`)
      const wrist = viewer.vrm.humanoid.getRawBoneNode(`${side}Hand`)
      if (!target || !elbow || !wrist) continue
      errors.push({ side,
        elbowCm: elbow.getWorldPosition(new THREE.Vector3()).distanceTo(new THREE.Vector3(...target[1])) * 100,
        wristCm: wrist.getWorldPosition(new THREE.Vector3()).distanceTo(new THREE.Vector3(...target[2])) * 100 })
    }
    setIkErrors(errors)
  }
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const element = event.target as HTMLElement | null
      if (element && ['INPUT', 'TEXTAREA', 'SELECT'].includes(element.tagName)) return
      if (event.code === 'Space') { event.preventDefault(); togglePlayback() }
      if (event.code === 'ArrowLeft') { event.preventDefault(); stepFrame(-1) }
      if (event.code === 'ArrowRight') { event.preventDefault(); stepFrame(1) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  return <div className="review-app">
    <header className="topbar"><div className="brand-mark">B</div><div className="brand-copy"><strong>BdSL Motion Review</strong><span>Video to avatar inspection</span></div><div className="topbar-spacer" /><span className="dataset-pill">Stabilized candidate · v5</span><span className="dataset-count">{recordings.length ? recordings.length.toLocaleString() : '…'} recordings</span></header>
    <div className="workspace">
      <aside className="library-panel">
        <div className="panel-heading"><span>RECORDINGS</span><strong>{filtered.length}</strong></div>
        <label htmlFor="recording-search" className="search-label">Find a sign or video</label>
        <input id="recording-search" className="search-input" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search LOVE, video02…" />
        <label className="filter-row"><input type="checkbox" checked={reviewOnly} onChange={(event) => setReviewOnly(event.target.checked)} /> Needs review only</label>
        <div className="recording-list" aria-label="Available recordings">
          {visible.map((name) => { const [gloss, video] = name.split('/'); return <button type="button" key={name} className={`recording-item ${name === recording ? 'selected' : ''}`} onClick={() => chooseRecording(name)}><span><strong>{gloss.replaceAll('_', ' ')}</strong><small>{video}</small></span>{quality[name]?.reviewFlag && <i className="review-dot" title="Needs review" />}</button> })}
          {filtered.length > 150 && <p className="list-note">Showing 150. Narrow the search to find more.</p>}
          {!filtered.length && <p className="list-note">No matching recordings.</p>}
        </div>
      </aside>
      <main className="review-main">
        <div className="review-title-row"><div><span className="eyebrow">CURRENT RECORDING</span><h1>{recording.split('/')[0].replaceAll('_', ' ')} <small>{recording.split('/')[1]}</small></h1></div><div className="record-nav"><button type="button" disabled={recordingIndex <= 0} onClick={() => chooseRecording(recordings[recordingIndex - 1])}>Previous</button><button type="button" disabled={recordingIndex < 0 || recordingIndex >= recordings.length - 1} onClick={() => chooseRecording(recordings[recordingIndex + 1])}>Next</button></div></div>
        <div className={`comparison-grid ${variant === '8' ? 'avatar-only-grid' : ''}`}>
          {variant !== '8' && <section className="media-panel"><div className="media-heading"><div><span className="panel-kicker">01 / SOURCE</span><strong>Recorded sign</strong></div><span className="media-label">Original video</span></div><div className="media-body video-body"><video key={base} ref={videoRef} src={`${base}/source.mp4`} muted playsInline preload="metadata" aria-label="Original sign video" onLoadedMetadata={(event) => { event.currentTarget.currentTime = playbackRef.current.time; event.currentTarget.playbackRate = speedRef.current; if (playbackRef.current.playing) void event.currentTarget.play() }} /></div></section>}
          <section className="media-panel"><div className="media-heading"><div><span className="panel-kicker">{variant === '8' ? '3D MOTION FILES' : '02 / EXTRACTED'}</span><strong>Avatar motion</strong></div><span className="media-label">{variant === '8' ? 'Direct BVH avatar fit' : variant === '7' ? 'Downloaded ExMR run' : variant === '6' ? 'Earlier ExMR run' : variant === '5' ? 'Stabilized v5' : variant === '4' ? 'Earlier v4' : 'Earlier v3'}</span></div><div className="media-body avatar-body" ref={hostRef} aria-label="3D avatar motion" /><div className="camera-actions"><span>View</span><button type="button" onClick={() => cameraView('front')}>Front</button><button type="button" onClick={() => cameraView('hands')}>Hands</button><button type="button" onClick={() => cameraView('side')}>Side</button></div></section>
        </div>
        <section className="transport-panel"><div className="transport-top"><strong>Playback</strong><span role="status">{status}</span><span className="time-readout">{time.toFixed(2)} / {duration.toFixed(2)} s</span></div><input className="timeline" type="range" min="0" max={duration || 1} step="0.001" value={time} disabled={!ready} onChange={(event) => seek(Number(event.target.value))} aria-label="Motion timeline" /><div className="transport-actions"><button type="button" className="play-button" disabled={!ready} onClick={togglePlayback}>{playing ? 'Pause' : 'Play'}</button><button type="button" disabled={!ready} onClick={() => seek(0)}>Start</button><button type="button" disabled={!ready} onClick={() => stepFrame(-1)}>← Frame</button><button type="button" disabled={!ready} onClick={() => stepFrame(1)}>Frame →</button><span className="frame-readout">Frame {frameIndex + 1} / {debug?.times.length ?? selectedQuality?.frames ?? 0}</span><label className="speed-picker">Speed <select value={speed} onChange={(event) => { const next = Number(event.target.value); setSpeed(next); if (videoRef.current) videoRef.current.playbackRate = next }}><option value={0.25}>0.25×</option><option value={0.5}>0.5×</option><option value={1}>1×</option></select></label></div></section>
        <p className="viewer-hint">Drag the avatar to rotate · Scroll to zoom · Space to play or pause · Arrow keys to step frames</p>
      </main>
      <aside className="inspection-panel">
        <div className="panel-heading"><span>INSPECTION</span></div>
        {variant === '8' ? <div className="inspection-section"><span className="eyebrow">DIRECT AVATAR FIT</span><p>Animation from the downloaded BVH skeleton. AMASS and ExMR results verified the same body and hand motion. No video is loaded in this view.</p></div> : <div className="inspection-section"><span className="eyebrow">AUTOMATED REVIEW · V4 BASELINE</span><div className={`quality-badge ${selectedQuality?.reviewFlag ? 'flagged' : 'clear'}`}>{selectedQuality ? selectedQuality.reviewFlag ? 'Needs review' : 'No automated flag' : 'Loading report'}</div><p>Compare the avatar with the source. These checks do not verify sign meaning or depth.</p></div>}
        <div className="inspection-section"><span className="eyebrow">AT THIS FRAME</span>{sides.map((side) => { const wrist = debug?.hand_orientation_valid?.[side]?.[frameIndex] ?? false; const finger = debug?.finger_shape_valid?.[side]?.[frameIndex] ?? false; return <div className="hand-status" key={side}><strong>{side === 'left' ? 'Left hand' : 'Right hand'}</strong><span><i className={wrist ? 'ok-dot' : 'missing-dot'} /> Wrist {wrist ? 'tracked' : 'missing'}</span><span><i className={finger ? 'ok-dot' : 'missing-dot'} /> Fingers {finger ? 'tracked' : 'missing'}</span></div> })}</div>
        {variant !== '8' && <div className="inspection-section"><span className="eyebrow">HAND QUALITY</span>{selectedQuality && sides.map((side) => <div className="quality-row" key={side}><strong>{side === 'left' ? 'Left' : 'Right'} hand</strong><span>Wrist frames <b>{Math.round(selectedQuality[`${side}WristRate`] * 100)}%</b></span><span>Finger frames <b>{Math.round(selectedQuality[`${side}FingerRate`] * 100)}%</b></span><span>Large wrist jumps <b>{selectedQuality[`${side}Jumps`]} v4 → {selectedQuality[`${side}V5Jumps`] ?? '…'} v5</b></span><span>Repaired frames <b>{selectedQuality[`${side}RepairedFrames`] ?? '…'}</b></span></div>)}</div>}
        {variant !== '8' && <div className="inspection-section"><span className="eyebrow">ARM TARGET CHECK</span><button type="button" className="secondary-action" disabled={!ready} onClick={measureIK}>Measure this frame</button>{ikErrors.map((error) => <p className="ik-result" key={error.side}>{error.side}: elbow {error.elbowCm.toFixed(1)} cm · wrist {error.wristCm.toFixed(1)} cm</p>)}</div>}
        <div className="inspection-section"><span className="eyebrow">COMPARE EXTRACTIONS</span><div className="variant-actions">{avatarOnlyAvailable && <button type="button" className={variant === '8' ? 'active' : ''} onClick={() => chooseVariant('8')}>BVH full avatar</button>}{downloadAvailable && <button type="button" className={variant === '7' ? 'active' : ''} onClick={() => chooseVariant('7')}>Downloaded ExMR</button>}{exmrAvailable && <button type="button" className={variant === '6' ? 'active' : ''} onClick={() => chooseVariant('6')}>Earlier ExMR</button>}<button type="button" className={variant === '5' ? 'active' : ''} onClick={() => chooseVariant('5')}>Stabilized v5</button><button type="button" className={variant === '4' ? 'active' : ''} onClick={() => chooseVariant('4')}>Earlier v4</button>{comparable.has(recording) && <button type="button" className={variant === '3' ? 'active' : ''} onClick={() => chooseVariant('3')}>Earlier v3</button>}</div></div>
      </aside>
    </div>
  </div>
}

export default App
