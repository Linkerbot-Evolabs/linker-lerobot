import { expect, test } from '@playwright/test'
import { configuredImageTopics, dailyRecordingTopics, effectiveRecordingTopics, recordingImageSummary, SYSTEM_TOPICS } from '../src/recordingSelection'
import type { RecordingPlan, RecordingSelection } from '../src/api'

const cameras = {
  head: { type: 'ros2_image', topic: '/head' },
  left: { type: 'ros2_image', topic: '/left' },
  right: { type: 'ros2_image', topic: '/right' },
  usb: { type: 'opencv' },
}
const selection: RecordingSelection = { camera_names: ['head', 'right'], ros_topics: null }

test('explicit selections override legacy image defaults, including an empty list', () => {
  expect(effectiveRecordingTopics(selection, cameras, true)).toEqual([...SYSTEM_TOPICS, '/head', '/left', '/right'].sort())
  expect(effectiveRecordingTopics(selection, cameras, false)).toEqual([...SYSTEM_TOPICS].sort())
  expect(effectiveRecordingTopics({ ...selection, ros_topics: [] }, cameras, true)).toEqual([...SYSTEM_TOPICS].sort())
  expect(effectiveRecordingTopics({ ...selection, ros_topics: ['/head', '/feedback'] }, cameras, false)).toEqual([...SYSTEM_TOPICS, '/head', '/feedback'].sort())
})

test('effective topics include selected publishers that are temporarily unavailable', () => {
  const plan = { raw: { effective_topics: ['/head', '/late_feedback'], subscribed_topics: { '/head': 'sensor_msgs/msg/CompressedImage' } } } as unknown as RecordingPlan
  expect(effectiveRecordingTopics(selection, cameras, false, plan)).toContain('/late_feedback')
  expect(effectiveRecordingTopics({ ...selection, ros_topics: [] }, cameras, true, plan)).not.toContain('/late_feedback')
  const legacy = { raw: { subscribed_topics: { '/feedback': 'std_msgs/msg/String' } } } as unknown as RecordingPlan
  expect(effectiveRecordingTopics(selection, cameras, true, legacy)).toContain('/feedback')
})

test('daily removes known image transports while retaining diagnostics, depth and unknown topics', () => {
  const selected = { ...selection, depth_topics: { front: '/depth' } }
  const topics = [...SYSTEM_TOPICS, '/head', '/left', '/right', '/depth', '/video', '/calibration', '/feedback', '/unknown']
  const types = { '/video': ['ffmpeg_image_transport_msgs/msg/FFMPEGPacket'], '/calibration': ['sensor_msgs/msg/CameraInfo'], '/feedback': ['std_msgs/msg/String'] }
  const daily = dailyRecordingTopics(selected, cameras, topics, types)
  expect(daily).toEqual([...SYSTEM_TOPICS, '/depth', '/calibration', '/feedback', '/unknown'])
  const summary = recordingImageSummary(selected, cameras, daily, types)
  expect(summary.imageTopics).toEqual(['/depth'])
  expect(summary.unknownTopics).toEqual(['/unknown'])
})

test('diagnostics includes all configured ROS cameras and identifies duplicate and raw-only cameras', () => {
  const topics = configuredImageTopics(cameras)
  expect(topics).toEqual(['/head', '/left', '/right'])
  const summary = recordingImageSummary(selection, cameras, topics)
  expect(summary.duplicateCameras).toEqual(['head', 'right'])
  expect(summary.rawOnlyCameras).toEqual(['left'])
  expect(summary.unknownTopics).toEqual([])
  expect(recordingImageSummary({ ...selection, camera_names: [] }, cameras, topics).duplicateCameras).toEqual([])
})
