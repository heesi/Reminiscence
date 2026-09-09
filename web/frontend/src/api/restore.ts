import type { RestoreResponse } from './types'

export interface RestoreOptions {
  file: File
  withScratch: boolean
  hr: boolean
}

/** 同步等待修复完成；超时由后端 read-timeout 控制。 */
export async function restorePhoto(options: RestoreOptions): Promise<RestoreResponse> {
  const form = new FormData()
  form.append('file', options.file)
  form.append('with_scratch', String(options.withScratch))
  form.append('hr', String(options.hr))

  let res: Response
  try {
    res = await fetch('/api/restore', {
      method: 'POST',
      body: form,
    })
  } catch {
    // 交给 messages.ts 映射为「连接异常」
    throw new Error('network error')
  }

  let data: RestoreResponse & { error_message?: string }
  try {
    data = (await res.json()) as RestoreResponse & { error_message?: string }
  } catch {
    throw new Error(res.ok ? 'invalid response' : `http ${res.status}`)
  }

  if (!res.ok) {
    throw new Error(data.error_message ?? `http ${res.status}`)
  }

  return data
}

/** 触发 FileController 的 attachment 响应 */
export function downloadRestoredUrl(restoredUrl: string): string {
  const separator = restoredUrl.includes('?') ? '&' : '?'
  return `${restoredUrl}${separator}download=true`
}
