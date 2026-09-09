<script setup lang="ts">
/**
 * 单页流程：idle → restoring → done | error
 * 修复完成后展示 CompareSlider；错误经 messages.ts 脱敏后交给 UserNotice。
 */
import { ref } from 'vue'
import { restorePhoto, downloadRestoredUrl } from './api/restore'
import type { AppPhase, RestoreResult } from './api/types'
import type { NoticeContent } from './utils/messages'
import { toUserNotice } from './utils/messages'
import CompareSlider from './components/CompareSlider.vue'
import ServiceStatus from './components/ServiceStatus.vue'
import UploadPanel from './components/UploadPanel.vue'
import UserNotice from './components/UserNotice.vue'

const phase = ref<AppPhase>('idle')
const errorNotice = ref<NoticeContent | null>(null)
const result = ref<RestoreResult | null>(null)
const uploadPanelRef = ref<InstanceType<typeof UploadPanel> | null>(null)
const serviceStatusRef = ref<InstanceType<typeof ServiceStatus> | null>(null)

async function handleSubmit(payload: {
  file: File
  withScratch: boolean
  hr: boolean
}) {
  phase.value = 'restoring'
  errorNotice.value = null
  result.value = null

  try {
    const response = await restorePhoto(payload)
    if (!response.success || !response.restored_url || !response.original_url) {
      throw new Error(response.error_message ?? 'restore failed')
    }
    result.value = {
      jobId: response.job_id,
      originalUrl: response.original_url,
      restoredUrl: response.restored_url,
    }
    phase.value = 'done'
    serviceStatusRef.value?.reload()
  } catch (err) {
    phase.value = 'error'
    errorNotice.value = toUserNotice(err, 'restore')
  }
}

function retry() {
  errorNotice.value = null
  phase.value = 'idle'
}

function startOver() {
  phase.value = 'idle'
  errorNotice.value = null
  result.value = null
  uploadPanelRef.value?.reset()
}
</script>

<template>
  <div class="page">
    <div class="shell">
      <header class="hero">
        <p class="eyebrow">Reminiscence</p>
        <h1>朝花夕拾</h1>
        <p class="divider" aria-hidden="true" />
        <p class="lead">让旧时光重新清晰，上传老照片即可对比修复并保存</p>
        <ServiceStatus ref="serviceStatusRef" />
      </header>

      <main class="workspace">
        <section v-if="phase !== 'done'" class="card">
          <UploadPanel
            ref="uploadPanelRef"
            :disabled="phase === 'restoring'"
            @submit="handleSubmit"
          />

          <UserNotice
            v-if="phase === 'error' && errorNotice"
            class="error-block"
            :tone="errorNotice.tone"
            :title="errorNotice.title"
            :message="errorNotice.message"
            action-label="再试一次"
            @action="retry"
          />
        </section>

        <section v-else-if="result" class="card result-card">
          <div class="success-head">
            <p class="success-title">修复完成</p>
            <p class="success-sub">拖动滑块，细品时光里的变化</p>
          </div>

          <CompareSlider
            :original-url="result.originalUrl"
            :restored-url="result.restoredUrl"
          />

          <div class="result-actions">
            <a class="btn primary" :href="downloadRestoredUrl(result.restoredUrl)" download>
              保存照片
            </a>
            <button type="button" class="btn ghost" @click="startOver">修复另一张</button>
          </div>
        </section>
      </main>

      <footer class="footer">
        <span>老照片修复 · 朝花夕拾</span>
      </footer>
    </div>
  </div>
</template>

<style scoped>
.page {
  min-height: 100vh;
  min-height: 100dvh;
  padding: 1.5rem 1.25rem 1.75rem;
}

.shell {
  max-width: 720px;
  margin: 0 auto;
}

.hero {
  text-align: center;
  margin-bottom: 1.5rem;
}

.eyebrow {
  margin: 0;
  letter-spacing: 0.22em;
  text-transform: uppercase;
  color: var(--accent-soft);
  font-size: 0.75rem;
  font-weight: 600;
}

.hero h1 {
  font-size: clamp(2.1rem, 6vw, 2.85rem);
  margin-top: 0.45rem;
  background: linear-gradient(135deg, var(--ink) 25%, var(--accent));
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
  line-height: 1.15;
}

.divider {
  width: 3.5rem;
  height: 2px;
  margin: 0.65rem auto;
  background: linear-gradient(90deg, transparent, var(--accent-soft), transparent);
}

.lead {
  margin: 0 auto;
  color: var(--ink-muted);
  font-size: 0.94rem;
  line-height: 1.5;
  white-space: nowrap;
}

.card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 1.75rem 1.5rem;
  box-shadow: var(--shadow);
}

.error-block {
  margin-top: 1.25rem;
}

.result-card {
  display: flex;
  flex-direction: column;
  gap: 1.25rem;
}

.success-head {
  text-align: center;
}

.success-title {
  margin: 0;
  font-family: 'Noto Serif SC', serif;
  font-size: 1.25rem;
  font-weight: 600;
  color: var(--ok);
}

.success-sub {
  margin: 0.4rem 0 0;
  font-size: 0.92rem;
  color: var(--ink-muted);
}

.result-actions {
  display: flex;
  justify-content: center;
  gap: 0.85rem;
  flex-wrap: wrap;
}

.btn {
  border-radius: var(--radius-pill);
  border: 1px solid transparent;
  padding: 0.7rem 1.5rem;
  font-weight: 600;
  font-size: 0.92rem;
  text-decoration: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
}

.btn.primary {
  background: linear-gradient(145deg, var(--accent-soft), var(--accent));
  color: #fff;
  box-shadow: 0 4px 18px rgba(122, 74, 40, 0.28);
}

.btn.ghost {
  border-color: var(--border);
  background: transparent;
  color: var(--ink-muted);
}

.footer {
  margin-top: 1.5rem;
  text-align: center;
  color: var(--ink-muted);
  font-size: 0.82rem;
  opacity: 0.85;
  letter-spacing: 0.04em;
}

@media (max-width: 640px) {
  .page {
    padding: 1.25rem 1rem 1.5rem;
  }

  .lead {
    white-space: normal;
    font-size: 0.88rem;
  }

  .card {
    padding: 1.35rem 1.1rem;
  }

  .result-actions {
    flex-direction: column;
    align-items: stretch;
  }
}
</style>
