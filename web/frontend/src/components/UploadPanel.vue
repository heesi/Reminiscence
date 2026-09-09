<script setup lang="ts">
/** 选图、选项（划痕 / HR）、本地校验与提交；预览用 object URL，reset 时 revoke。 */
import { computed, ref } from 'vue'
import type { NoticeContent } from '../utils/messages'
import { toUserNotice } from '../utils/messages'
import RestoreProgress from './RestoreProgress.vue'
import UserNotice from './UserNotice.vue'

const props = defineProps<{
  disabled?: boolean
}>()

const emit = defineEmits<{
  submit: [payload: { file: File; withScratch: boolean; hr: boolean }]
}>()

const fileInput = ref<HTMLInputElement | null>(null)
const selectedFile = ref<File | null>(null)
const previewUrl = ref<string | null>(null)
const withScratch = ref(false)
const hr = ref(false)
const localNotice = ref<NoticeContent | null>(null)

const canSubmit = computed(() => !!selectedFile.value && !props.disabled)

function showNotice(raw: unknown, context: 'restore' | 'upload' = 'upload') {
  localNotice.value = toUserNotice(raw, context)
}

function clearNotice() {
  localNotice.value = null
}

function onFileChange(event: Event) {
  clearNotice()
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  if (!file) return

  if (file.size > 20 * 1024 * 1024) {
    showNotice('图片大小超过 20MB', 'upload')
    input.value = ''
    return
  }

  if (previewUrl.value) {
    URL.revokeObjectURL(previewUrl.value)
  }

  selectedFile.value = file
  previewUrl.value = URL.createObjectURL(file)
}

function pickFile() {
  if (!props.disabled) {
    fileInput.value?.click()
  }
}

function onScratchChange() {
  if (!withScratch.value) {
    hr.value = false
  }
}

function submit() {
  if (!selectedFile.value || props.disabled) return
  if (hr.value && !withScratch.value) {
    showNotice('高分辨率模式需要先开启划痕修复', 'upload')
    return
  }
  clearNotice()
  emit('submit', {
    file: selectedFile.value,
    withScratch: withScratch.value,
    hr: hr.value,
  })
}

function reset() {
  clearNotice()
  if (previewUrl.value) {
    URL.revokeObjectURL(previewUrl.value)
  }
  selectedFile.value = null
  previewUrl.value = null
  withScratch.value = false
  hr.value = false
  if (fileInput.value) {
    fileInput.value.value = ''
  }
}

defineExpose({ reset })
</script>

<template>
  <section class="upload-panel">
    <input
      ref="fileInput"
      type="file"
      accept="image/jpeg,image/png,image/webp"
      class="hidden"
      @change="onFileChange"
    />

    <div
      v-if="!previewUrl"
      class="dropzone"
      :class="{ disabled }"
      role="button"
      tabindex="0"
      @click="pickFile"
      @keydown.enter="pickFile"
      @keydown.space.prevent="pickFile"
    >
      <div class="drop-icon" aria-hidden="true">
        <svg width="48" height="48" viewBox="0 0 40 40" fill="none">
          <rect x="6" y="10" width="28" height="22" rx="3" stroke="currentColor" stroke-width="1.5" />
          <circle cx="14" cy="18" r="2.5" fill="currentColor" opacity="0.5" />
          <path d="M6 28l8-7 6 5 5-4 9 8" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" />
        </svg>
      </div>
      <p class="dz-title">点击选择老照片</p>
      <p class="dz-sub">支持 JPG / PNG / WebP · 最大 20MB</p>
    </div>

    <div v-else class="preview-box">
      <img :src="previewUrl" alt="待修复预览" />
      <div class="preview-badge">待修复</div>
      <RestoreProgress v-if="disabled" />
    </div>

    <div class="options-row">
      <label class="option-chip" :class="{ active: withScratch }">
        <input v-model="withScratch" type="checkbox" :disabled="disabled" @change="onScratchChange" />
        <span>划痕修复</span>
      </label>
      <label class="option-chip" :class="{ active: hr, disabled: !withScratch }">
        <input v-model="hr" type="checkbox" :disabled="!withScratch || disabled" />
        <span>高分辨率增强</span>
      </label>
    </div>

    <UserNotice
      v-if="localNotice"
      :tone="localNotice.tone"
      :title="localNotice.title"
      :message="localNotice.message"
    />

    <div class="actions">
      <button type="button" class="btn ghost" :disabled="disabled" @click="reset">
        重新选择
      </button>
      <button type="button" class="btn primary" :disabled="!canSubmit" @click="submit">
        {{ disabled ? '修复中…' : '开始修复' }}
      </button>
    </div>
  </section>
</template>

<style scoped>
.upload-panel {
  display: flex;
  flex-direction: column;
  gap: 1.35rem;
}

.hidden {
  display: none;
}

.dropzone {
  border: 2px dashed var(--border-strong);
  border-radius: var(--radius-md);
  padding: 2.75rem 1.5rem;
  text-align: center;
  background: linear-gradient(180deg, var(--bg-elevated) 0%, var(--bg-card) 100%);
  cursor: pointer;
  transition: border-color 0.25s, box-shadow 0.25s;
}

.dropzone:hover:not(.disabled) {
  border-color: var(--accent-soft);
  box-shadow: 0 0 0 5px var(--accent-glow);
}

.dropzone.disabled {
  opacity: 0.65;
  cursor: not-allowed;
}

.drop-icon {
  color: var(--accent-soft);
  margin-bottom: 0.75rem;
}

.dz-title {
  margin: 0;
  font-family: 'Noto Serif SC', serif;
  font-size: 1.15rem;
  font-weight: 600;
}

.dz-sub {
  margin: 0.45rem 0 0;
  color: var(--ink-muted);
  font-size: 0.92rem;
}

.preview-box {
  position: relative;
  height: 280px;
  border-radius: var(--radius-md);
  overflow: hidden;
  border: 1px solid var(--border);
  background: #1a1612;
  box-shadow: var(--shadow-sm);
}

.preview-box img {
  width: 100%;
  height: 100%;
  object-fit: contain;
  display: block;
}

.preview-badge {
  position: absolute;
  top: 14px;
  left: 14px;
  padding: 0.28rem 0.7rem;
  border-radius: var(--radius-pill);
  background: rgba(0, 0, 0, 0.55);
  color: #fff;
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  z-index: 2;
}

.options-row {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 0.85rem;
}

.option-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.55rem 1.1rem;
  border-radius: var(--radius-pill);
  border: 1px solid var(--border);
  background: var(--bg-card);
  cursor: pointer;
  font-size: 0.92rem;
  transition: border-color 0.2s, background 0.2s, box-shadow 0.2s;
  user-select: none;
}

.option-chip input {
  accent-color: var(--accent);
}

.option-chip.active {
  border-color: var(--accent-soft);
  background: rgba(196, 160, 122, 0.12);
  box-shadow: inset 0 0 0 1px rgba(196, 160, 122, 0.2);
}

.option-chip.disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.actions {
  display: flex;
  gap: 0.85rem;
  justify-content: center;
  padding-top: 0.25rem;
}

.btn {
  border-radius: var(--radius-pill);
  border: 1px solid transparent;
  padding: 0.72rem 1.6rem;
  font-weight: 600;
  font-size: 0.95rem;
  min-width: 7.5rem;
}

.btn.primary {
  background: linear-gradient(145deg, var(--accent-soft), var(--accent));
  color: #fff;
  box-shadow: 0 4px 18px rgba(122, 74, 40, 0.28);
}

.btn.primary:hover:not(:disabled) {
  box-shadow: 0 6px 22px rgba(122, 74, 40, 0.34);
}

.btn.primary:disabled {
  opacity: 0.5;
}

.btn.ghost {
  background: transparent;
  border-color: var(--border);
  color: var(--ink-muted);
}

.btn.ghost:hover:not(:disabled) {
  border-color: var(--accent-soft);
  color: var(--ink);
}

@media (max-width: 640px) {
  .preview-box {
    height: 240px;
  }

  .dropzone {
    padding: 2rem 1rem;
  }

  .actions {
    flex-direction: column;
    align-items: stretch;
  }

  .btn {
    min-width: unset;
  }
}
</style>
