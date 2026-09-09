/**
 * 后端原始错误 → 前端展示文案。
 * 刻意不暴露 HTTP 状态码、checkpoint 路径等技术细节。
 */

export type NoticeTone = 'error' | 'warn' | 'info'

export interface NoticeContent {
  tone: NoticeTone
  title: string
  message: string
}

export function toUserNotice(raw: unknown, context: 'restore' | 'upload' | 'health' = 'restore'): NoticeContent {
  const text = extractText(raw).toLowerCase()

  // --- 上传校验 ---
  if (context === 'upload') {
    if (text.includes('20mb') || text.includes('大小')) {
      return {
        tone: 'warn',
        title: '照片过大',
        message: '请选择 20MB 以内的 JPG、PNG 或 WebP 图片。',
      }
    }
    if (text.includes('高分辨率') || text.includes('划痕')) {
      return {
        tone: 'info',
        title: '选项提示',
        message: '开启高分辨率前，请先勾选「划痕修复」。',
      }
    }
  }

  // --- 网络 / 服务 ---
  if (
    text.includes('failed to fetch')
    || text.includes('network')
    || text.includes('无法连接')
    || (context === 'health' && (text.includes('health') || text.includes('http')))
  ) {
    return {
      tone: 'warn',
      title: '连接异常',
      message: '暂时无法连接服务，请确认网络后刷新页面。',
    }
  }

  if (text.includes('503') || text.includes('service unavailable') || text.includes('checkpoint') || text.includes('权重')) {
    return {
      tone: 'warn',
      title: '服务准备中',
      message: '修复功能暂时不可用，请稍后再试。',
    }
  }

  if (text.includes('timeout') || text.includes('timed out') || text.includes('超时')) {
    return {
      tone: 'warn',
      title: '等待超时',
      message: '本次修复用时较长，请稍后重试，或换一张较小的照片。',
    }
  }

  if (text.includes('400') || text.includes('bad request') || text.includes('划痕修复')) {
    return {
      tone: 'info',
      title: '无法处理',
      message: '当前选项无法处理这张照片，请调整选项后重试。',
    }
  }

  if (text.includes('404') || text.includes('不存在') || text.includes('过期')) {
    return {
      tone: 'warn',
      title: '照片已失效',
      message: '预览已过期，请重新上传一张照片。',
    }
  }

  if (context === 'restore') {
    return {
      tone: 'error',
      title: '未能完成修复',
      message: '请换一张照片重试；若多次失败，请稍后再试。',
    }
  }

  return {
    tone: 'warn',
    title: '暂时不可用',
    message: '请稍后再试。',
  }
}

function extractText(raw: unknown): string {
  if (raw instanceof Error) {
    return raw.message
  }
  if (typeof raw === 'string') {
    return raw
  }
  return 'unknown error'
}

/** 顶部状态条文案；hint 与 label 拼成一行展示 */
export function serviceStatusLabel(status: 'ok' | 'degraded' | 'fail' | 'loading' | 'offline'): {
  label: string
  hint: string | null
  tone: 'ok' | 'warn' | 'fail' | 'muted'
} {
  switch (status) {
    case 'loading':
      return { label: '正在连接', hint: null, tone: 'muted' }
    case 'ok':
      return { label: '服务就绪', hint: null, tone: 'ok' }
    case 'degraded':
      return {
        label: '部分可用',
        hint: '基础修复可尝试，部分增强暂不可用',
        tone: 'warn',
      }
    case 'fail':
      return {
        label: '暂不可用',
        hint: '修复功能准备中，请稍后再试',
        tone: 'fail',
      }
    case 'offline':
      return {
        label: '未连接',
        hint: '请确认服务已启动后刷新',
        tone: 'fail',
      }
  }
}
