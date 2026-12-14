import { expect, type APIRequestContext } from '@playwright/test'

/** Delete only the task and recordings created by the current mock-backend test. */
export async function cleanupTask(request: APIRequestContext, taskId: string) {
  const response = await request.get('/api/episodes', { params: { task_id: taskId } })
  expect(response.ok(), await response.text()).toBeTruthy()
  for (const episode of await response.json()) {
    expect(episode.task_id).toBe(taskId)
    const removed = await request.delete(`/api/episodes/${episode.id}`)
    expect(removed.ok(), await removed.text()).toBeTruthy()
  }
  const removed = await request.delete(`/api/tasks/${taskId}`)
  expect(removed.ok(), await removed.text()).toBeTruthy()
}
