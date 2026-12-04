<template>
  <div class="app-layout">
    <!-- 侧边栏 -->
    <aside class="sidebar">
      <div class="logo-area">
        <div class="logo-icon">🧠</div>
        <h1>RAG 智能助手</h1>
      </div>

      <div class="sidebar-content">
        <div class="section-title">知识库设置</div>

        <div class="upload-box">
          <el-upload
            class="upload-dragger"
            drag
            action="#"
            :auto-upload="false"
            :on-change="handleFileChange"
            :show-file-list="true"
            :limit="1"
            :on-exceed="handleExceed"
            ref="uploadRef"
          >
            <el-icon class="upload-icon"><UploadFilled /></el-icon>
            <div class="upload-text">
              <p>点击或拖拽文件至此</p>
              <span>支持 PDF, DOCX, TXT, CSV</span>
            </div>
          </el-upload>
        </div>

        <div class="form-group">
          <label>集合名称</label>
          <el-input
            v-model="collectionName"
            placeholder="例如: agent_rag"
            class="custom-input"
          >
            <template #prefix>
              <el-icon><Collection /></el-icon>
            </template>
          </el-input>
        </div>

        <el-button
          type="primary"
          class="action-btn upload-btn"
          :loading="uploading"
          @click="submitUpload"
        >
          {{ uploading ? '正在解析入库...' : '立即解析入库' }}
        </el-button>

        <div v-if="uploadSuccess" class="success-tip">
          <el-icon><CircleCheckFilled /></el-icon>
          <span>入库成功，快去提问吧！</span>
        </div>
      </div>

      <div class="sidebar-footer">
        <p>Bale Knowledge</p>
      </div>
    </aside>

    <!-- 主聊天区域 -->
    <main class="chat-main">
      <!-- 顶部导航 -->
      <header class="chat-header">
        <div class="header-info">
          <h2>智能问答</h2>
          <span class="status-badge">
            <span class="status-dot"></span>
            当前集合: {{ collectionName }}
          </span>
        </div>
        <div class="header-actions">
          <el-button circle icon="Delete" class="header-action-btn" @click="clearHistory" title="清空对话" />
        </div>
      </header>

      <!-- 消息列表 -->
      <div class="messages-container" ref="messagesRef">
        <div v-if="messages.length === 0" class="welcome-screen">
          <div class="welcome-icon">👋</div>
          <h3>你好！我是你的专属知识助手</h3>
          <p>请在左侧上传文档，然后在这里向我提问。</p>
          <div class="feature-list">
            <div class="feature-item">
              <el-icon><Document /></el-icon>
              <span>文档解析</span>
            </div>
            <div class="feature-item">
              <el-icon><Search /></el-icon>
              <span>精准检索</span>
            </div>
            <div class="feature-item">
              <el-icon><ChatLineRound /></el-icon>
              <span>智能问答</span>
            </div>
          </div>
        </div>

        <transition-group name="message-fade">
          <div
            v-for="(msg, index) in messages"
            :key="index"
            :class="['message-row', msg.role]"
          >
            <div class="avatar">
              <el-avatar :size="40" :icon="msg.role === 'user' ? User : Service" :class="msg.role" />
            </div>
            <div class="message-content">
              <div class="bubble" v-html="renderMarkdown(msg.content)"></div>

              <!-- 引用来源卡片 -->
              <div v-if="msg.sources && msg.sources.length > 0" class="sources-card">
                <div class="sources-header" @click="toggleSources(index)">
                  <el-icon><CollectionTag /></el-icon>
                  <span>参考依据 ({{ msg.sources.length }})</span>
                  <el-icon :class="['arrow', { rotated: msg.showSources }]"><ArrowDown /></el-icon>
                </div>
                <div v-show="msg.showSources" class="sources-list">
                  <div v-for="(source, sIndex) in msg.sources" :key="sIndex" class="source-item">
                    <div class="source-meta">
                      <span class="index">#{{ sIndex + 1 }}</span>
                      <span class="source-name" :title="source.source || '未知来源'">
                        {{ source.source || '未知来源' }}
                      </span>
                      <span class="score">余弦相似度: {{ source.score.toFixed(4) }}</span>
                    </div>
                    <div class="source-text">{{ source.content }}</div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </transition-group>

        <div v-if="thinking" class="message-row assistant thinking-row">
          <div class="avatar">
            <el-avatar :size="40" :icon="Service" class="assistant" />
          </div>
          <div class="message-content">
            <div class="bubble thinking-bubble">
              <span class="dot"></span><span class="dot"></span><span class="dot"></span>
            </div>
          </div>
        </div>
      </div>

      <!-- 输入区域 -->
      <div class="input-wrapper">
        <div class="input-box">
          <el-input
            v-model="inputQuery"
            placeholder="输入您的问题，按 Enter 发送..."
            type="textarea"
            :autosize="{ minRows: 1, maxRows: 5 }"
            resize="none"
            class="chat-input"
            @keydown.enter.prevent="sendMessage"
          />
          <el-button
            type="primary"
            circle
            class="send-btn"
            :disabled="!inputQuery.trim() || thinking"
            @click="sendMessage"
          >
            <el-icon><Position /></el-icon>
          </el-button>
        </div>
        <div class="input-footer">
          <span>按 Enter 发送，Shift + Enter 换行</span>
        </div>
      </div>
    </main>
  </div>
</template>

<script setup>
import { ref, nextTick } from 'vue'
import {
  UploadFilled, User, Service, Position, Collection,
  CircleCheckFilled, Delete, Document, Search, ChatLineRound,
  CollectionTag, ArrowDown
} from '@element-plus/icons-vue'
import { ElMessage } from 'element-plus'
import axios from 'axios'
import MarkdownIt from 'markdown-it'

const md = new MarkdownIt({ html: false, breaks: true, linkify: true })
const API_BASE = 'http://localhost:5000/api/vector'

// State
const collectionName = ref('agent_rag')
const uploadRef = ref(null)
const fileToUpload = ref(null)
const uploading = ref(false)
const uploadSuccess = ref(false)

const inputQuery = ref('')
const messages = ref([])
const thinking = ref(false)
const messagesRef = ref(null)

// Markdown 渲染
const renderMarkdown = (text) => {
  return md.render(text || '')
}

// Toggle Sources
const toggleSources = (index) => {
  const msg = messages.value[index]
  msg.showSources = !msg.showSources
}

// 清空历史
const clearHistory = () => {
  messages.value = []
}

// File Upload Logic
const handleFileChange = (file) => {
  fileToUpload.value = file.raw
  uploadSuccess.value = false
}

const handleExceed = () => {
  ElMessage.warning('每次仅支持上传一个文件，请移除旧文件后再试')
}

const submitUpload = async () => {
  if (!fileToUpload.value) {
    ElMessage.warning('请先选择文件')
    return
  }

  uploading.value = true
  uploadSuccess.value = false

  try {
    const formData = new FormData()
    formData.append('file', fileToUpload.value)
    formData.append('collection_name', collectionName.value)

    const response = await axios.post(`${API_BASE}/upload_file`, formData, {
      headers: { 'Content-Type': 'multipart/form-data' }
    })

    if (response.data.success) {
      ElMessage.success('上传并入库成功！')
      uploadSuccess.value = true
      uploadRef.value.clearFiles()
      fileToUpload.value = null
    }
  } catch (error) {
    console.error(error)
    ElMessage.error(error.response?.data?.message || '上传失败')
  } finally {
    uploading.value = false
  }
}

// Chat Logic
const sendMessage = async () => {
  const query = inputQuery.value.trim()
  if (!query || thinking.value) return

  messages.value.push({
    role: 'user',
    content: query
  })

  inputQuery.value = ''
  thinking.value = true
  scrollToBottom()

  try {
    const response = await axios.post(`${API_BASE}/query`, {
      question: query,
      collection_name: collectionName.value
    })

    if (response.data.success) {
      messages.value.push({
        role: 'assistant',
        content: response.data.answer,
        sources: response.data.sources,
        showSources: false // 默认折叠引用
      })
    } else {
       messages.value.push({
        role: 'assistant',
        content: '抱歉，我遇到了一些问题：' + response.data.message
      })
    }
  } catch (error) {
    const message = error.response?.data?.message
      || '网络错误或服务不可用，请检查后端服务是否启动。'
    messages.value.push({
      role: 'assistant',
      content: message
    })
  } finally {
    thinking.value = false
    scrollToBottom()
  }
}

const scrollToBottom = () => {
  nextTick(() => {
    if (messagesRef.value) {
      messagesRef.value.scrollTop = messagesRef.value.scrollHeight
    }
  })
}
</script>

<style>
/* 覆盖全局 #app 的居中限宽与内边距，让侧栏贴到浏览器最左 */
#app {
  max-width: none;
  margin: 0;
  padding: 0;
}
</style>

<style scoped>
/* 全局布局 */
.app-layout {
  /* ===== 芭乐 Guava 主题色板（统一在此微调） ===== */
  --guava-blush: #FDD7D0;     /* 浅粉：页眉/输入区背景 */
  --peel-citron: #EAE7B4;     /* 淡黄绿：点缀 */
  --flesh-sorbet: #F19E96;    /* 珊瑚粉：主按钮/用户气泡 */
  --flesh-dk: #D97B6F;        /* 深珊瑚：按钮渐变/悬停 */
  --guava-saga: #B2BA69;       /* 橄榄绿：助手/状态 */
  --guava-saga-dk: #8A9347;   /* 深橄榄：文字级强调 */
  --fruit-pulp: #F8ECD7;      /* 奶油：侧栏/助手气泡 */
  --guava-mist: #F2F4E6;      /* 淡果绿：主聊天区/输入框/卡片白 */
  --guava-mist-soft: #F7F8EE; /* 更浅的淡绿：卡片悬浮 */
  --ink: #4A4A38;             /* 暖墨色：主文字 */
  --ink-soft: #7A7A66;        /* 次级文字 */

  display: flex;
  height: 100vh;
  width: 100vw;
  background-color: #efe9df;
  font-family: 'PingFang SC', 'Microsoft YaHei', sans-serif;
  overflow: hidden;
}

/* 侧边栏样式 */
.sidebar {
  width: 320px;
  background: var(--fruit-pulp); /* 奶油底取代深色 */
  color: var(--ink);
  display: flex;
  flex-direction: column;
  box-shadow: 4px 0 15px rgba(60, 60, 30, 0.08);
  z-index: 10;
  transition: all 0.3s ease;
}

.logo-area {
  padding: 30px 20px;
  display: flex;
  align-items: center;
  gap: 12px;
  border-bottom: 1px solid rgba(178, 186, 105, 0.25);
}

.logo-icon {
  font-size: 28px;
}

.logo-area h1 {
  font-size: 20px;
  font-weight: 600;
  margin: 0;
  letter-spacing: 1px;
  background: linear-gradient(45deg, var(--flesh-sorbet), var(--guava-saga));
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}

.sidebar-content {
  flex: 1;
  padding: 20px;
  overflow-y: auto;
}

.section-title {
  font-size: 12px;
  color: var(--guava-saga-dk);
  margin-bottom: 15px;
  text-transform: uppercase;
  letter-spacing: 1px;
}

.upload-box {
  margin-bottom: 20px;
}

/* 深度定制 Element Plus 上传组件 */
:deep(.el-upload-dragger) {
  background-color: rgba(255, 255, 255, 0.45) !important;
  border: 1.5px dashed rgba(178, 186, 105, 0.5) !important;
  border-radius: 12px !important;
  transition: all 0.3s;
}

:deep(.el-upload-dragger:hover) {
  border-color: var(--flesh-sorbet) !important;
  background-color: rgba(253, 215, 208, 0.35) !important;
}

.upload-icon {
  font-size: 40px;
  color: var(--guava-saga-dk);
  margin-bottom: 10px;
}

.upload-text p {
  color: var(--ink);
  margin: 0 0 5px 0;
  font-size: 14px;
}

.upload-text span {
  color: var(--ink-soft);
  font-size: 12px;
}

.form-group {
  margin-bottom: 20px;
}

.form-group label {
  display: block;
  font-size: 13px;
  color: var(--ink-soft);
  margin-bottom: 8px;
}

:deep(.custom-input .el-input__wrapper) {
  background-color: #FBF5E9;
  box-shadow: none;
  border: 1px solid rgba(178, 186, 105, 0.4);
  border-radius: 8px;
  transition: border-color 0.2s;
}

/* 聚焦时边框改为橄榄绿，覆盖 Element Plus 默认蓝 */
:deep(.custom-input .el-input__wrapper.is-focus),
:deep(.custom-input .el-input__wrapper:focus) {
  border-color: var(--guava-saga-dk) !important;
  box-shadow: 0 0 0 2px rgba(178, 186, 105, 0.25) !important;
}

:deep(.custom-input .el-input__inner) {
  color: var(--ink);
}

.action-btn {
  width: 100%;
  height: 44px;
  font-size: 15px;
  border-radius: 10px;
  font-weight: 500;
  border: none;
  background: linear-gradient(135deg, var(--flesh-sorbet), var(--flesh-dk));
  box-shadow: 0 4px 12px rgba(241, 158, 150, 0.4);
}

/* hover/active 覆盖 Element Plus 默认蓝色主题，改为橄榄绿 */
.action-btn:hover,
.action-btn:focus,
.action-btn:active {
  background: linear-gradient(135deg, var(--guava-saga), var(--guava-saga-dk)) !important;
  border: none !important;
  color: #fff !important;
  box-shadow: 0 4px 12px rgba(138, 147, 71, 0.4) !important;
}

/* disabled/loading 态：保持珊瑚粉，覆盖 Element Plus 默认蓝 */
.action-btn.is-disabled,
.action-btn:disabled {
  background: linear-gradient(135deg, var(--flesh-sorbet), var(--flesh-dk)) !important;
  border: none !important;
  color: #fff !important;
  opacity: 0.7;
}

.success-tip {
  margin-top: 15px;
  padding: 10px;
  background: rgba(178, 186, 105, 0.18);
  border-radius: 8px;
  display: flex;
  align-items: center;
  gap: 8px;
  color: var(--guava-saga-dk);
  font-size: 13px;
}

.sidebar-footer {
  padding: 20px;
  text-align: center;
  border-top: 1px solid rgba(178, 186, 105, 0.25);
  color: var(--ink-soft);
  font-size: 12px;
}

/* 主区域样式 */
.chat-main {
  flex: 1;
  display: flex;
  flex-direction: column;
  background: var(--guava-mist);
  position: relative;
}

.chat-header {
  height: 70px;
  background: var(--guava-blush);
  border-bottom: 1px solid rgba(178, 186, 105, 0.3);
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 30px;
  box-shadow: 0 2px 6px rgba(60, 60, 30, 0.04);
}

.header-info h2 {
  margin: 0 0 5px 0;
  font-size: 18px;
  color: var(--ink);
}

.status-badge {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--ink-soft);
  background: rgba(255, 255, 255, 0.65);
  padding: 2px 8px;
  border-radius: 12px;
}

.status-dot {
  width: 6px;
  height: 6px;
  background: var(--guava-saga-dk);
  border-radius: 50%;
}

/* 页眉右侧清空对话按钮：hover 变橄榄绿，覆盖 Element Plus 默认蓝 */
.header-action-btn {
  color: var(--guava-saga-dk);
  border-color: rgba(178, 186, 105, 0.4);
  background: rgba(255, 255, 255, 0.5);
}

.header-action-btn:hover,
.header-action-btn:focus,
.header-action-btn:active {
  background: var(--guava-saga) !important;
  border-color: var(--guava-saga-dk) !important;
  color: #fff !important;
}

.messages-container {
  flex: 1;
  padding: 30px;
  overflow-y: auto;
  scroll-behavior: smooth;
}

/* 欢迎屏幕 */
.welcome-screen {
  height: 100%;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  color: var(--ink-soft);
}

.welcome-icon {
  font-size: 60px;
  margin-bottom: 20px;
}

.welcome-screen h3 {
  color: var(--ink);
  font-size: 24px;
  margin: 0 0 10px 0;
}

.feature-list {
  display: flex;
  gap: 20px;
  margin-top: 40px;
}

.feature-item {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10px;
  padding: 20px;
  background: var(--fruit-pulp);
  border-radius: 12px;
  width: 100px;
  box-shadow: 0 4px 12px rgba(60, 60, 30, 0.06);
  transition: transform 0.3s;
}

.feature-item:hover {
  transform: translateY(-5px);
}

.feature-item .el-icon {
  font-size: 24px;
  color: var(--guava-saga-dk);
}

/* 消息气泡 */
.message-row {
  display: flex;
  gap: 15px;
  margin-bottom: 30px;
  max-width: 800px;
  margin-left: auto;
  margin-right: auto;
}

.message-row.user {
  flex-direction: row-reverse;
}

.avatar .el-avatar {
  box-shadow: 0 2px 8px rgba(60, 60, 30, 0.12);
}

.avatar .assistant {
  background: linear-gradient(135deg, var(--guava-saga), var(--guava-saga-dk));
}

.avatar .user {
  background: linear-gradient(135deg, var(--flesh-sorbet), var(--flesh-dk));
}

.message-content {
  max-width: 80%;
}

.bubble {
  padding: 15px 20px;
  border-radius: 16px;
  font-size: 15px;
  line-height: 1.7;
  position: relative;
  box-shadow: 0 2px 8px rgba(60, 60, 30, 0.06);
}

.user .bubble {
  background: linear-gradient(135deg, var(--flesh-sorbet) 0%, var(--flesh-dk) 100%);
  color: #fff;
  border-bottom-right-radius: 4px;
}

.assistant .bubble {
  background: var(--fruit-pulp);
  color: var(--ink);
  border-bottom-left-radius: 4px;
}

/* 引用源卡片 */
.sources-card {
  margin-top: 10px;
  background: var(--guava-mist-soft);
  border-radius: 12px;
  overflow: hidden;
  border: 1px solid rgba(178, 186, 105, 0.35);
  box-shadow: 0 2px 8px rgba(60, 60, 30, 0.04);
}

.sources-header {
  padding: 10px 15px;
  background: var(--guava-blush);
  display: flex;
  align-items: center;
  gap: 8px;
  cursor: pointer;
  font-size: 13px;
  font-weight: 600;
  color: var(--ink);
  transition: background 0.2s;
}

.sources-header:hover {
  background: rgba(253, 215, 208, 0.6);
}

.sources-header .arrow {
  margin-left: auto;
  transition: transform 0.3s;
}

.sources-header .arrow.rotated {
  transform: rotate(180deg);
}

.sources-list {
  padding: 0 15px 15px 15px;
}

.source-item {
  margin-top: 12px;
  padding-top: 12px;
  border-top: 1px dashed rgba(178, 186, 105, 0.4);
}

.source-item:first-child {
  border-top: none;
}

.source-meta {
  display: flex;
  justify-content: space-between;
  margin-bottom: 4px;
  font-size: 12px;
}

.source-meta .index {
  color: var(--flesh-dk);
  font-weight: bold;
  white-space: nowrap;
}

.source-meta .source-name {
  flex: 1;
  min-width: 0;
  margin: 0 8px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--ink-soft);
}

.source-meta .score {
  color: var(--ink-soft);
  white-space: nowrap;
}

.source-text {
  font-size: 13px;
  color: var(--ink-soft);
  line-height: 1.5;
}

/* 输入区域 */
.input-wrapper {
  padding: 20px 30px 30px 30px;
  background: linear-gradient(to top, var(--guava-blush) 80%, rgba(253, 215, 208, 0) 100%);
  display: flex;
  flex-direction: column;
  align-items: center;
}

.input-box {
  width: 100%;
  max-width: 800px;
  position: relative;
  background: var(--guava-mist-soft);
  border-radius: 24px;
  box-shadow: 0 4px 20px rgba(60, 60, 30, 0.08);
  border: 1px solid rgba(178, 186, 105, 0.35);
  transition: all 0.3s;
}

.input-box:focus-within {
  box-shadow: 0 4px 24px rgba(241, 158, 150, 0.25);
  border-color: var(--flesh-sorbet);
}

:deep(.chat-input .el-textarea__inner) {
  box-shadow: none;
  border: none;
  background: transparent;
  padding: 15px 50px 15px 20px; /* 右侧留出按钮空间 */
  font-size: 15px;
  resize: none;
}

.send-btn {
  position: absolute;
  right: 10px;
  bottom: 10px; /* 或 align with single line */
  width: 36px;
  height: 36px;
  border: none;
  background: linear-gradient(135deg, var(--flesh-sorbet), var(--flesh-dk));
}

/* 发送钮 hover 同样改为橄榄绿，覆盖 Element Plus 默认蓝 */
.send-btn:hover,
.send-btn:focus,
.send-btn:active {
  background: linear-gradient(135deg, var(--guava-saga), var(--guava-saga-dk)) !important;
  border: none !important;
  color: #fff !important;
}

/* 发送钮 disabled（空输入）态：保持珊瑚粉，覆盖 Element Plus 默认蓝 */
.send-btn.is-disabled,
.send-btn:disabled {
  background: linear-gradient(135deg, var(--flesh-sorbet), var(--flesh-dk)) !important;
  border: none !important;
  color: #fff !important;
  opacity: 0.6;
}

.input-footer {
  margin-top: 10px;
  font-size: 12px;
  color: var(--ink-soft);
}

/* 思考动画 */
.thinking-bubble {
  padding: 10px 15px !important;
}

.thinking .dot {
  display: inline-block;
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background-color: var(--guava-saga);
  margin: 0 3px;
  animation: jump 1.4s infinite ease-in-out;
}

.thinking .dot:nth-child(1) { animation-delay: 0s; }
.thinking .dot:nth-child(2) { animation-delay: 0.2s; }
.thinking .dot:nth-child(3) { animation-delay: 0.4s; }

@keyframes jump {
  0%, 100% { transform: translateY(0); }
  50% { transform: translateY(-6px); }
}

/* 消息过渡动画 */
.message-fade-enter-active,
.message-fade-leave-active {
  transition: all 0.4s ease;
}

.message-fade-enter-from,
.message-fade-leave-to {
  opacity: 0;
  transform: translateY(20px);
}

/* Markdown 样式适配 */
:deep(.bubble p) {
  margin: 0 0 8px 0;
}

:deep(.bubble p:last-child) {
  margin: 0;
}

:deep(.bubble ul), :deep(.bubble ol) {
  padding-left: 20px;
  margin: 8px 0;
}

:deep(.bubble code) {
  background: rgba(0, 0, 0, 0.1);
  padding: 2px 4px;
  border-radius: 4px;
  font-family: monospace;
}

.user :deep(.bubble code) {
  background: rgba(255, 255, 255, 0.2);
}
</style>
