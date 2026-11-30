import { Context } from '@deepseek-ai/cordis'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import Tools from '@deepseek-ai/dsh-tools'
import Subprocess from '@deepseek-ai/dsh-subprocess-local'
import Runner from '@deepseek-ai/dsh-cordis-host-runner'
import * as upstream from './plugins/dsh-evolve-loop/src/index.js'
import * as scoped from '../../src/index.js'
import {cp,readFile,writeFile,mkdtemp} from 'node:fs/promises'
import {join,basename} from 'node:path'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
const parent=fileURLToPath(new URL('.',import.meta.url))
const fixture=fileURLToPath(new URL('../../tests/fixtures/task/',import.meta.url))
const code=`return { inject:['evolve'],apply(ctx){
  let turns=0
  ctx.effect(()=>ctx.evolve.register('select', async pop=>(await pop.rows()).at(-1).id))
  const base=ctx.evolve.getProvider('loop')
  ctx.effect(()=>ctx.evolve.register('loop', async(args,e)=>{
    const result=await base.run(args,e)
    await e.files.append('turns.txt',String(++turns)+' ')
    return result
  }))
}}`
async function run(plugin,variant) {
  process.env.ORGANON_VARIANT=variant
  const task=await mkdtemp(join(parent,'case-'))
  await cp(fixture,task,{recursive:true})
  const agent={id:'S-compare',session:{id:'S-compare',header:{cwd:task}},inject(){},steer(){}}
  const ctx=new Context()
  const modelInputs=[], outputs=[]
  try {
    for(const dep of [SystemPrompt,Tools,Subprocess,Runner]) await ctx.plugin(dep)
    await ctx.plugin({name:'fixture',apply(s){s.provide('subagents',{
      getProvider:()=>({}),async start(_,r){
        const id=basename(r.confine.root)
        modelInputs.push([id,r.persona,r.prompt,r.agentOptions,r.confine.allowShell])
        const src=join(r.confine.root,'solution.py')
        await writeFile(src,(await readFile(src,'utf8')).replace(/VALUE = (\d+)/,(_,v)=>'VALUE = '+(Number(v)+2)))
        return {result:Promise.resolve({output:[]}),dispose(){}}
      }
    })}})
    await ctx.plugin(plugin)
    const call=(name,args)=>ctx.tools.get(name).execute(args,{agent,name,callId:name,signal:new AbortController().signal})
    const def=await call('evolve_define',{name:'parity',purpose:'parity',host_code:code})
    const act=await call('evolve_activate',{plugin_id:def.plugin_id})
    assert.equal(act.ok,true,act.message)
    for(let i=0;i<3;i++) outputs.push(await call('evolve_run',{max_budget:6,candidates:2,max_population:3,k:2}))
    return {modelInputs,outputs,rows:await readFile(join(task,'run/population.jsonl'),'utf8'),turns:await readFile(join(task,'run/turns.txt'),'utf8')}
  } finally { await ctx.fiber.dispose() }
}
const reference=await run(upstream,'v1')
for(const mode of ['v1','v2']){
  const observed=await run(scoped,mode)
  assert.deepEqual(observed,reference)
  console.log(mode, 'matches upstream:',observed.outputs, 'turns:',observed.turns)
}

