<script setup lang="ts">
/**
 * 修复前后对比滑块：底层两张图叠放，原图用 clip-path 按 sliderPos 裁切。
 * 支持指针拖拽与左右方向键微调（±2%）。
 */
// clip-path 裁切原图实现滑块对比，避免双图宽度对齐
import { onMounted, onUnmounted, ref } from 'vue'
import { downloadRestoredUrl } from '../api/restore'

defineProps<{
  originalUrl: string
  restoredUrl: string
}>()

const containerRef = ref<HTMLElement | null>(null)
const sliderPos = ref(50)
const dragging = ref(false)

function updatePosition(clientX: number) {
  const el = containerRef.value
  if (!el) return
  const rect = el.getBoundingClientRect()
  const ratio = ((clientX - rect.left) / rect.width) * 100
  sliderPos.value = Math.min(100, Math.max(0, ratio))
}

function onPointerDown(event: PointerEvent) {
  dragging.value = true
  containerRef.value?.setPointerCapture(event.pointerId)
  updatePosition(event.clientX)
}

function onPointerMove(event: PointerEvent) {
  if (!dragging.value) return
  updatePosition(event.clientX)
}

function onPointerUp(event: PointerEvent) {
  dragging.value = false
  containerRef.value?.releasePointerCapture(event.pointerId)
}

function onKeydown(event: KeyboardEvent) {
  if (event.key === 'ArrowLeft') {
    sliderPos.value = Math.max(0, sliderPos.value - 2)
  } else if (event.key === 'ArrowRight') {
    sliderPos.value = Math.min(100, sliderPos.value + 2)
  }
}

onMounted(() => {
  window.addEventListener('keydown', onKeydown)
})

onUnmounted(() => {
  window.removeEventListener('keydown', onKeydown)
})
</script>

<template>
  <section class="compare-section">
    <div
      ref="containerRef"
      class="compare-slider"
      :class="{ dragging }"
      @pointerdown="onPointerDown"
      @pointermove="onPointerMove"
      @pointerup="onPointerUp"
      @pointercancel="onPointerUp"
    >
      <img class="image after" :src="restoredUrl" alt="修复后" draggable="false" />
      <img
        class="image before"
        :src="originalUrl"
        alt="修复前"
        draggable="false"
        :style="{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }"
      />

      <div class="divider" :style="{ left: `${sliderPos}%` }">
        <span class="handle" aria-hidden="true">
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
            <path d="M5 4L2 8l3 4M11 4l3 4-3 4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" />
          </svg>
        </span>
      </div>

      <span class="label left">修复前</span>
      <span class="label right">修复后</span>
    </div>

    <p class="hint">拖动中间滑块对比细节，或使用键盘 ← → 微调</p>
  </section>
</template>

<style scoped>
.compare-section {
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
}

.compare-slider {
  position: relative;
  width: 100%;
  height: min(48vh, 420px);
  border-radius: var(--radius-md);
  overflow: hidden;
  border: 1px solid rgba(0, 0, 0, 0.1);
  background: #14110e;
  touch-action: none;
  user-select: none;
  cursor: ew-resize;
  box-shadow: var(--shadow-sm);
}

.compare-slider.dragging {
  cursor: grabbing;
}

.image {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: contain;
  pointer-events: none;
}

.before {
  z-index: 2;
}

.divider {
  position: absolute;
  top: 0;
  bottom: 0;
  width: 2px;
  background: rgba(255, 255, 255, 0.95);
  transform: translateX(-50%);
  z-index: 3;
  box-shadow: 0 0 12px rgba(0, 0, 0, 0.4);
}

.handle {
  position: absolute;
  top: 50%;
  left: 50%;
  transform: translate(-50%, -50%);
  width: 40px;
  height: 40px;
  border-radius: 50%;
  background: #fff;
  color: var(--accent);
  display: grid;
  place-items: center;
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.28);
}

.label {
  position: absolute;
  bottom: 14px;
  z-index: 4;
  padding: 0.28rem 0.65rem;
  border-radius: var(--radius-pill);
  background: rgba(20, 17, 14, 0.62);
  backdrop-filter: blur(4px);
  color: #fff;
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.05em;
}

.label.left {
  left: 14px;
}

.label.right {
  right: 14px;
}

.hint {
  margin: 0;
  text-align: center;
  color: var(--ink-muted);
  font-size: 0.88rem;
}
</style>
