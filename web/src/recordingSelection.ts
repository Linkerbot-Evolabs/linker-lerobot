import type { RecordingPlan, RecordingSelection } from '@/api'

export type RecordingCameras = Record<string, { type?: string; topic?: string | null }>
export const SYSTEM_TOPICS = ['/robot_io_descriptor', '/data/sub_task']
export const IMAGE_TYPES = new Set([
  'sensor_msgs/msg/Image', 'sensor_msgs/msg/CompressedImage', 'theora_image_transport/msg/Packet',
  'ffmpeg_image_transport_msgs/msg/FFMPEGPacket', 'linkerbot_video_transport_msgs/msg/FFMPEGPacket',
])

export function configuredImageTopics(cameras: RecordingCameras): string[] {
  return [...new Set(Object.values(cameras).flatMap(c => c.type === 'ros2_image' && c.topic ? [c.topic] : []))]
}

// Defaults describe intent, including selected topics whose publishers have not appeared yet.
// Keep compatibility with older backends that only report subscriptions.
export function effectiveRecordingTopics(
  selection: RecordingSelection, cameras: RecordingCameras, includeImages: boolean, plan?: RecordingPlan,
): string[] {
  const defaults = plan?.raw.effective_topics ?? (plan
    ? Object.keys(plan.raw.subscribed_topics)
    : includeImages ? configuredImageTopics(cameras) : [])
  return [...new Set([...(plan?.raw.required_topics ?? SYSTEM_TOPICS), ...(selection.ros_topics ?? defaults)])].sort()
}

export function recordingImageSummary(
  selection: RecordingSelection, cameras: RecordingCameras, topics: string[],
  topicTypes: Record<string, string[]> = {}, requiredTopics = SYSTEM_TOPICS,
) {
  const configured = new Set(configuredImageTopics(cameras))
  const depth = new Set(Object.values(selection.depth_topics ?? {}))
  const imageTopics = topics.filter(t => configured.has(t) || depth.has(t) || topicTypes[t]?.some(type => IMAGE_TYPES.has(type)))
  const unknownTopics = topics.filter(t => !imageTopics.includes(t) && !requiredTopics.includes(t) && topicTypes[t]?.length !== 1)
  const synchronized = selection.camera_names ?? Object.keys(cameras)
  const recorded = Object.entries(cameras).filter(([, c]) => c.type === 'ros2_image' && c.topic && topics.includes(c.topic))
  return {
    imageTopics, unknownTopics,
    duplicateCameras: recorded.filter(([name]) => synchronized.includes(name)).map(([name]) => name),
    rawOnlyCameras: recorded.filter(([name]) => !synchronized.includes(name)).map(([name]) => name),
  }
}

export function dailyRecordingTopics(
  selection: RecordingSelection, cameras: RecordingCameras, topics: string[], topicTypes: Record<string, string[]>,
): string[] {
  const images = new Set(recordingImageSummary(selection, cameras, topics, topicTypes).imageTopics)
  const depth = new Set(Object.values(selection.depth_topics ?? {}))
  // Depth mappings are an explicit training choice. Unknown types are kept for operator review.
  return topics.filter(t => !images.has(t) || depth.has(t))
}
