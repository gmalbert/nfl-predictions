function run(task, options) {
  const {onProgress,...payload}=options
  return new Promise((resolve,reject)=>{
    const worker=new Worker(new URL('./training.worker.js',import.meta.url),{type:'module'})
    worker.onmessage=({data})=>{if(data.progress!=null) onProgress?.(data.progress); else {worker.terminate();data.error?reject(new Error(data.error)):resolve(data.result)}}
    worker.onerror=event=>{worker.terminate();reject(new Error(event.message))}
    worker.postMessage({task,...payload})
  })
}
export const runMonteCarlo=options=>run('monteCarlo',options)
export const generatePredictions=options=>run('generate',options)
