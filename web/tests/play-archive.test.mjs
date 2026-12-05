import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {mkdir,mkdtemp,readFile,readdir,rm,writeFile} from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import test from 'node:test'
import {resolvePlayArchive} from '../scripts/play-archive.mjs'

const bytes=Buffer.from('original archive')
const spec={
  filename:'archive.gz',
  url:'https://example.test/archive.gz',
  size:bytes.length,
  sha256:createHash('sha256').update(bytes).digest('hex'),
}

async function setup(t) {
  const root=await mkdtemp(path.join(os.tmpdir(),'play-archive-test-'))
  t.after(()=>rm(root,{recursive:true,force:true}))
  const dataDir=path.join(root,'data')
  await mkdir(dataDir)
  return {dataDir,cacheDir:path.join(root,'cache'),spec}
}

test('uses the verified local file without downloading',async t=>{
  const options=await setup(t)
  const local=path.join(options.dataDir,spec.filename)
  await writeFile(local,bytes)
  assert.equal(await resolvePlayArchive({...options,fetcher:()=>assert.fail('Unexpected fetch')}),local)
})

test('ignores an old pointer, downloads the pinned asset, and reuses the checked cache',async t=>{
  const options=await setup(t)
  const local=path.join(options.dataDir,spec.filename)
  const pointer='version https://git-lfs.github.com/spec/v1'
  await writeFile(local,pointer)
  let requests=0
  const fetcher=async url=>{assert.equal(url,spec.url);requests++;return new Response(bytes)}
  const archive=await resolvePlayArchive({...options,fetcher})
  assert.deepEqual(await readFile(archive),bytes)
  assert.equal(await resolvePlayArchive({...options,fetcher}),archive)
  assert.equal(requests,1)
  assert.equal(await readFile(local,'utf8'),pointer)
  await writeFile(archive,Buffer.alloc(bytes.length))
  assert.equal(await resolvePlayArchive({...options,fetcher}),archive)
  assert.deepEqual(await readFile(archive),bytes)
  assert.equal(requests,2)
})

test('rejects corrupt, oversized, and unavailable downloads without caching them',async t=>{
  const options=await setup(t)
  for(const [response,pattern] of [
    [new Response(Buffer.alloc(bytes.length)),/SHA-256/],
    [new Response(Buffer.alloc(bytes.length+1)),/larger than expected/],
    [new Response(null,{status:404}),/HTTP 404/],
  ]) {
    await assert.rejects(resolvePlayArchive({...options,fetcher:async()=>response}),pattern)
    assert.deepEqual(await readdir(path.join(options.cacheDir,spec.sha256)),[])
  }
})
