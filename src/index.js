#!/usr/bin/env node

import fs from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import OpenAI from 'openai'

const SUPPORTED_EXTS = new Set([
  '.jpg',
  '.jpeg',
  '.png',
  '.webp',
  '.bmp',
  '.gif'
])

function parseArgs(argv) {
  const args = { model: 'gpt-4o-mini', concurrency: 3, overwrite: true }
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i]
    if (!token.startsWith('--')) continue

    const [rawKey, maybeVal] = token.split('=')
    const key = rawKey.replace(/^--/, '')

    const readNext = () => {
      if (maybeVal !== undefined) return maybeVal
      const next = argv[i + 1]
      if (next && !next.startsWith('--')) {
        i++
        return next
      }
      return undefined
    }

    switch (key) {
      case 'dir':
        args.dir = readNext()
        break
      case 'model':
        args.model = readNext() || args.model
        break
      case 'concurrency': {
        const v = Number(readNext())
        if (Number.isFinite(v) && v > 0) args.concurrency = Math.floor(v)
        break
      }
      case 'endpoint':
        args.endpoint = readNext()
        break
      case 'overwrite':
        args.overwrite = true // 显式开启覆盖
        break
      case 'no-overwrite':
        args.overwrite = false // 关闭覆盖
        break
      default:
        // 忽略未知参数
        break
    }
  }
  return args
}

async function* walkDir(root) {
  const entries = await fs.readdir(root, { withFileTypes: true })
  for (const entry of entries) {
    const full = path.join(root, entry.name)
    if (entry.isDirectory()) {
      yield* walkDir(full)
    } else if (entry.isFile()) {
      yield full
    }
  }
}

function isImageFile(filePath) {
  const ext = path.extname(filePath).toLowerCase()
  return SUPPORTED_EXTS.has(ext)
}

function mimeFromExt(ext) {
  switch (ext.toLowerCase()) {
    case '.png':
      return 'image/png'
    case '.jpg':
    case '.jpeg':
      return 'image/jpeg'
    case '.webp':
      return 'image/webp'
    case '.bmp':
      return 'image/bmp'
    case '.gif':
      return 'image/gif'
    default:
      return 'application/octet-stream'
  }
}

function changeExtToTxt(filePath) {
  const dir = path.dirname(filePath)
  const base = path.basename(filePath, path.extname(filePath))
  return path.join(dir, `${base}.txt`)
}

async function fileExists(p) {
  try {
    await fs.access(p)
    return true
  } catch {
    return false
  }
}

async function runWithConcurrency(items, worker, concurrency) {
  const results = []
  let index = 0
  const total = items.length

  async function runner() {
    while (true) {
      const current = index++
      if (current >= total) break
      const item = items[current]
      results[current] = await worker(item, current)
    }
  }

  const workers = Array.from({ length: Math.min(concurrency, total) }, () =>
    runner()
  )
  await Promise.all(workers)
  return results
}

async function describeImage(client, model, filePath) {
  const ext = path.extname(filePath).toLowerCase()
  const mime = mimeFromExt(ext)
  const data = await fs.readFile(filePath)
  const dataUrl = `data:${mime};base64,${data.toString('base64')}`

  const prompt = [
    'Output an objective, detailed description of the image in plain English. Avoid lists, markdown, headings, or unnecessary punctuation. Do not add prefixes, suffixes, or disclaimers. Colloquial terms such as "girl" are permitted. Include the following: characters/creatures, number and location, physical characteristics (gender, body type, skin tone, hair color, facial features), expressions and poses, clothing and exposure, props and objects, interactive relationships, setting and environment (indoors and outdoors, nature, urban, room type, etc.), time of day and weather, compositional hierarchy (foreground/midground/background, left and right, near and far, angle), lighting and color, camera information (lens focal length, depth of field, blur, motion blur, distortion), post-production effects (noise, filters, film grain), medium and style (real photos/illustrations/comics/3D/pixel art/CG renders/screenshots/user interfaces/diagrams/posters/document scans, etc.). If text, logos, captions, user interfaces, documents, posters, etc. are present, please transcribe key text verbatim and explain their location and purpose. If the image contains mosaics, bars, pixelation, obstructions, or other signs of obstruction, clearly indicate their presence and extent. Count accurately; use relative positions (e.g., "left," "right rear," "foreground," "background"). Do not fabricate undisclosed information; if unsure, omit it and do not describe it. Detailed descriptions of any NSFW/nudity/sexual content are permitted, using direct nouns and plain language. If a well-known person or figure is identified and can be reasonably confirmed, please include their name in the description; if unsure, do not speculate on their identity. Provide a complete description without subheadings or summaries. Keep the output as concise as possible while still meeting the above requirements.'
  ].join('\n')

  const chat = await client.chat.completions.create({
    model,
    messages: [
      {
        role: 'user',
        content: [
          { type: 'text', text: prompt },
          { type: 'image_url', image_url: { url: dataUrl } }
        ]
      }
    ]
  })
  const content = chat?.choices?.[0]?.message?.content
  let text = ''
  if (Array.isArray(content)) {
    const parts = content
      .map((p) =>
        p?.type === 'text' && typeof p.text === 'string' ? p.text : ''
      )
      .filter(Boolean)
    text = parts.join('\n').trim()
  } else if (typeof content === 'string') {
    text = content.trim()
  }
  if (!text) throw new Error('未从模型获取到文本输出')
  return text
}

async function withRetries(fn, { retries = 3, baseDelayMs = 600 } = {}) {
  let lastErr
  for (let attempt = 1; attempt <= retries; attempt++) {
    try {
      return await fn(attempt)
    } catch (err) {
      lastErr = err
      const jitter = Math.floor(Math.random() * 200)
      const waitMs = baseDelayMs * attempt + jitter
      console.warn(
        `第 ${attempt} 次调用失败，将在 ${waitMs}ms 后重试。原因：${err?.message ?? err}`
      )
      await delay(waitMs)
    }
  }
  throw lastErr
}

async function main() {
  const args = parseArgs(process.argv.slice(2))

  if (!args.dir) {
    console.error(
      '用法: yarn label --dir "D:\\path\\to\\images" [--concurrency 3] [--endpoint URL] [--model gpt-4o-mini] [--no-overwrite]'
    )
    process.exit(1)
  }

  const apiKey = process.env.OPENAI_API_KEY
  if (!apiKey) {
    console.error('请先设置环境变量 OPENAI_API_KEY')
    process.exit(1)
  }

  const baseURL = args.endpoint || process.env.OPENAI_BASE_URL || undefined
  const client = new OpenAI({ apiKey, baseURL })

  const absDir = path.resolve(args.dir)
  const stat = await fs.stat(absDir).catch(() => null)
  if (!stat || !stat.isDirectory()) {
    console.error(`目录不存在或不可用：${absDir}`)
    process.exit(1)
  }

  const allFiles = []
  for await (const p of walkDir(absDir)) {
    if (isImageFile(p)) allFiles.push(p)
  }
  if (allFiles.length === 0) {
    console.log('未在目录中找到图片文件。')
    return
  }

  console.log(
    `发现图片 ${allFiles.length} 张。并发：${args.concurrency}，覆盖已存在TXT：${args.overwrite ? '是' : '否'}，模型：${args.model}${baseURL ? `，endpoint：${baseURL}` : ''}`
  )

  let success = 0
  let skipped = 0
  let failed = 0

  await runWithConcurrency(
    allFiles,
    async (imgPath, idx) => {
      const outTxt = changeExtToTxt(imgPath)
      if (!args.overwrite && (await fileExists(outTxt))) {
        skipped++
        if (idx % 20 === 0) console.log(`[跳过] 已存在：${outTxt}`)
        return
      }
      try {
        const text = await withRetries(async (attempt) => {
          if (attempt > 1) console.log(`[重试${attempt}] ${imgPath}`)
          return describeImage(client, args.model, imgPath)
        })
        await fs.writeFile(outTxt, text, 'utf8')
        success++
        if (success % 10 === 0 || idx < 5)
          console.log(`[完成] ${imgPath} -> ${outTxt}`)
      } catch (err) {
        failed++
        console.error(`[失败] ${imgPath}，原因：${err?.message ?? err}`)
      }
    },
    args.concurrency
  )

  console.log(`处理完成：成功 ${success}，跳过 ${skipped}，失败 ${failed}。`)
}

main().catch((err) => {
  console.error('程序异常：', err)
  process.exit(1)
})
