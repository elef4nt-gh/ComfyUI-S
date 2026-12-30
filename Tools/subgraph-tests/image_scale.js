// Use run.swift with a disposable server, two images in output/Projects/2026.
const {selectImage, openImageBrowser, imageFolder, browserSelection, openImageDropdown} =
  await import('/extensions/sdmlx/js/sdmlx_image_browser.js')
const check = (v, msg) => { if (!v) throw Error(msg) }
const command = window.comfyAPI.maskeditor.maskEditorExtension.commands.find(c => c.id === 'Comfy.MaskEditor.OpenMaskEditor')
const store = () => document.querySelector('#vue-app').__vue_app__.config.globalProperties.$pinia._s.get('maskEditor')
const wait = async (test, msg) => {
  for (let i=0; i<100; i++) { const result=test(); if (result) return result; await sl(60) }
  throw Error(msg)
}
const source = 'Projects/2026/pic1.png [output]'
for (const vue of [false, true]) {
  await app.ui.settings.setSettingValueAsync('Comfy.VueNodes.Enabled', vue)
  app.graph.clear()
  app.canvas.ds.scale=1
  app.canvas.ds.offset=[0,0]
  let node=LiteGraph.createNode('SDMLX_LoadImageScale')
  node.pos=[100,180]
  app.graph.add(node)
  selectImage(node,{type:'output', subfolder:'Projects/2026', filename:'pic1.png'})
  await sl(600)
  const [image,mp,original]=node.widgets
  const args={e:{canvasX:node.pos[0]+node.size[0]-25},node,canvas:app.canvas}
  mp.setValue(1.75,args)
  if (vue) {
    const sw=document.querySelector('.cs-scale-switch')
    const inc=document.querySelector('[data-widget-name=scale_to_mp] [data-testid=increment]')
    const b=sw.getBoundingClientRect(), a=inc.getBoundingClientRect()
    const imageRow=document.querySelector('[data-widget-name="image"]').getBoundingClientRect()
    check(b.width>0 && a.right<b.left && Math.abs(a.top+a.bottom-b.top-b.bottom)<1,'Scale row alignment')
    check(Math.abs(imageRow.right-b.right-2)<0.5,'Scale switch right inset')
    check(sw.getAttribute('aria-checked')==='true','MP switch starts off')
    sw.click()
  } else {
    check(original.hidden, 'Classic row still visible')
    mp.onClick(args)
  }
  await sl(200)
  check(original.value===true && mp.value===1.75,'Original size or MP changed')
  for (let pass=0; pass<2; pass++) {
    await wait(()=>node.imgs?.length,'Missing preview')
    app.canvas.selectNode(node)
    await command.function()
    const editor=await wait(()=>document.querySelector('[data-testid="mask-editor-root"]'),'No editor')
    await wait(()=>store()?.maskCtx,'No mask')
    await sl(350)
    store().maskCtx.fillRect(10+40*pass,10,35,35)
    const save=[...editor.closest('[role=dialog]').querySelectorAll('button')].find(b=>(b.title||b.textContent.trim())==='Save')
    save.click()
    await wait(()=>!editor.isConnected,'Save failed')
    await sl(300)
    const edit=node.widgets[0].value
    check(edit.startsWith('clipspace/'),'Missing composite')
    const id=node.id
    await app.loadGraphData(app.graph.serialize())
    node=app.graph.getNodeById(id)
    await sl(300)
    check(imageFolder(node).subfolder==='Projects/2026' && browserSelection(node)===source,'Lost source '+pass+JSON.stringify(node.properties))
    const {output}=await app.graphToPrompt()
    const inputs=output[id].inputs
    check(inputs.image===edit && inputs.original_size===true && inputs.scale_to_mp===1.75,'Bad workflow '+JSON.stringify(inputs))
    const dlg=openImageBrowser(node)
    await wait(()=>dlg.querySelector('.sdmlx-current')?.textContent.includes('pic1.png'),'Missing original highlight')
    dlg.close()
  }
  await openImageDropdown(node,{},null,1)
  check(node.widgets[0].value==='Projects/2026/pic2.png [output]' && browserSelection(node)===node.widgets[0].value,'Next image failed')
}
return 'PASS MP row, repeated mask edits, workflow reload, gallery selection and arrow in both renderers'
