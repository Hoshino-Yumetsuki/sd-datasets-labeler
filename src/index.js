#!/usr/bin/env node

import fs from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import OpenAI from 'openai'
import sharp from 'sharp'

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
      case 'compress':
        args.compress = true
        break
      default:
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

async function describeImage(
  client,
  model,
  filePath,
  { compress = false } = {}
) {
  const ext = path.extname(filePath).toLowerCase()
  const mime = mimeFromExt(ext)
  let data = await fs.readFile(filePath)

  if (compress && ext === '.png') {
    try {
      const buf = await sharp(data, { sequentialRead: true })
        .png({ compressionLevel: 9, effort: 10, adaptiveFiltering: true })
        .toBuffer()
      if (buf.length < data.length) data = buf
    } catch (_e) {
      throw new Error('未安装可选依赖 sharp，请先运行：yarn add sharp')
    }
  }

  const dataUrl = `data:${mime};base64,${data.toString('base64')}`

  const prompt = [
    '请用通俗易懂的英语提供图片的详细客观描述。这将用于图片说明。请避免使用列表、Markdown 格式、标题或不必要的标点符号。请勿添加前缀、后缀或免责声明。可以使用诸如“女孩、胸部、裸露”之类的口语化词语。描述应包含以下内容：人物/生物、数量和位置、物理特征（性别、体型、肤色、发色、面部特征）、表情和姿势、服饰和曝光、道具和物体、互动关系、场景和环境（室内和室外、自然、城市、房间类型等）、时间和天气、构图层次（前景/中景/背景、左右、远近、角度）、灯光和色彩。如果图片包含文字、徽标、标题、用户界面、文档、海报等，请逐字转录关键文字并注明其位置和用途。如果图片包含马赛克、条纹、像素化、遮挡或其他遮挡，请清晰标明其存在及范围。请准确计数；使用相对位置（例如，“左”、“右后”、“前景”、“背景”）。请勿捏造未公开的信息；如果不确定，请省略而非描述。允许使用直接名词和通俗易懂的语言详细描述任何 NSFW/裸露/性内容。如果识别出知名人物并可合理确认，请在描述中包含其姓名；如果不确定，请勿推测其身份。请提供完整的描述；请勿使用标题或摘要，也不要添加描述或推断图片的类别或信息，例如“未显示其他元素或图形。无法确定这是屏幕截图还是特意创建的图像”。这是不允许的。'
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
    `发现图片 ${allFiles.length} 张。并发：${args.concurrency}，覆盖已存在TXT：${args.overwrite ? '是' : '否'}，模型：${args.model}${baseURL ? `，endpoint：${baseURL}` : ''}，压缩：${args.compress ? '开' : '关'}`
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
          return describeImage(client, args.model, imgPath, {
            compress: !!args.compress
          })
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
