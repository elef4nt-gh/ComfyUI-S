// Disposable picker fixture only. The test panel returns a folder containing
// Album/{first.png,next.png,notes.txt}. Use an isolated preferences domain.
if (!window.__comfyTestFolderPicker) throw Error('Run only with the disposable folder picker fixture')
const {openImageBrowser, imageFolder, openImageDropdown} = await import('/extensions/sdmlx/js/sdmlx_image_browser.js')
const {openPromptBrowser} = await import('/extensions/sdmlx/js/sdmlx_prompt_browser.js')
const check = (v, msg) => {if (!v) throw Error(msg)}
let dlg
const wait = async (test, msg) => {
  for (let i=0;i<100;i++) {const result=test(); if(result)return result; await sl(60)}
  throw Error(msg+' '+dlg?.innerText.slice(0,200))
}
const pick = async selector => (await wait(()=>dlg.querySelector(selector),selector)).click()
const pin = async () => {
  await sl(150)
  await pick('.sdmlx-pin')
  await wait(()=>dlg.querySelector('.sdmlx-pinned [aria-pressed=true]'),'Pin not selected')
}
app.graph.clear()
const node=LiteGraph.createNode('SDMLX_LoadImageScale')
app.graph.add(node)
dlg=openImageBrowser(node)
await pin()
await pick('.sdmlx-folder[title=Album]')
const card=await wait(()=>dlg.querySelector('.sdmlx-image'),'Image missing')
await wait(()=>card.querySelector('img')?.naturalWidth,'Thumbnail')
check(!dlg.querySelector('.sdmlx-trash'),'Unexpected delete action')
card.click()
await wait(()=>!dlg.open,'Image selection')
const ref=node.widgets[0].value
check(/^@pin-[a-f0-9]{16}\/Album\/first.png$/.test(ref),'Reference '+ref)
await wait(()=>node.imgs?.[0]?.naturalWidth,'Node preview')
await openImageDropdown(node, {}, null, 1)
check(node.widgets[0].value.endsWith('/Album/next.png'),'Next image')
const prompt={properties:{},widgets:[{name:'prompt',value:1},{name:'prompt_1',value:''}]}
dlg=openPromptBrowser(prompt)
await pick('.sdmlx-pinned button')
await pick('.sdmlx-folder[title=Album]')
const text=await wait(()=>[...dlg.querySelectorAll('.sdmlx-image')].find(e=>e.textContent.includes('notes.txt')),'Text missing')
text.click()
await wait(()=>!dlg.open,'Prompt selection')
check(prompt.widgets[1].value==='test prompt','Text')
dlg=openPromptBrowser(prompt)
await wait(()=>dlg.querySelector('.sdmlx-current')?.textContent.includes('notes.txt'),'Prompt restore')
dlg.close()
dlg=openImageBrowser(node)
await wait(()=>dlg.querySelector('.sdmlx-current')?.textContent.includes('next.png'),'Image restore')
await pick('.sdmlx-unpin')
await wait(()=>!dlg.querySelector('.sdmlx-pinned') && dlg.querySelector('[aria-pressed=true]')?.textContent==='Input','Unpin')
await pin()
check(imageFolder(node).type===ref.split('/')[0].slice(1),'ID changed')
await wait(()=>dlg.querySelector('.sdmlx-current')?.textContent.includes('next.png'),'Restore after re-pin')
dlg.close()
return 'PASS native bridge, shared pins, thumbnail, preview, arrows, prompt, unpin and re-pin'
