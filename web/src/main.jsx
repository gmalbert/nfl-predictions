import { Component, lazy, Suspense, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import '@fontsource-variable/source-sans-3'
import './styles.css'
const HomePage=lazy(()=>import('./native/home.jsx').then(m=>({default:m.HomePage})))
const HistoricalPage=lazy(()=>import('./native/historical.jsx').then(m=>({default:m.HistoricalPage})))
const PropsPage=lazy(()=>import('./native/props.jsx').then(m=>({default:m.PropsPage})))
const ParlayPage=lazy(()=>import('./native/props.jsx').then(m=>({default:m.ParlayPage})))
const PerformancePage=lazy(()=>import('./native/performance.jsx').then(m=>({default:m.PerformancePage})))
const pages=[{url:'/',title:'Home',icon:'🏈',View:HomePage},{url:'/Historical_Data',title:'Historical Data',icon:'📊',View:HistoricalPage},{url:'/Player_Props',title:'Player Props',icon:'🎯',View:PropsPage},{url:'/Parlay_Builder',title:'Parlay Builder',icon:'🎲',View:ParlayPage},{url:'/Model_Performance',title:'Model Performance',icon:'📈',View:PerformancePage}]
class Boundary extends Component {state={error:null};static getDerivedStateFromError(error){return {error}};render(){return this.state.error?<div role="alert" className="alert error">{this.state.error.message}<button className="button" onClick={()=>this.setState({error:null})}>Retry</button></div>:this.props.children}}
function App(){
 const [url,setUrl]=useState(location.pathname+location.search),[sidebar,setSidebar]=useState(false),[sidebarTarget,setSidebarTarget]=useState(null)
 const current=pages.find(p=>p.url.toLowerCase()===location.pathname.replace(/\/$/,'').toLowerCase())??pages[0],View=current.View
 useEffect(()=>{const pop=()=>setUrl(location.pathname+location.search);window.addEventListener('popstate',pop);return()=>window.removeEventListener('popstate',pop)},[])
 useEffect(()=>{document.title=current.title==='Home'?'NFL Outcome Predictor':`${current.title} · NFL Outcome Predictor`},[current])
 function navigate(event){const link=event.target.closest('a[href]');if(!link||event.defaultPrevented||event.button!==0||event.metaKey||event.ctrlKey||event.shiftKey||event.altKey||link.download||link.target==='_blank')return;const target=new URL(link.href);if(target.origin!==location.origin||target.hash||target.pathname.startsWith('/static/'))return;event.preventDefault();history.pushState({},'',target);setUrl(target.pathname+target.search);window.scrollTo(0,0);if(matchMedia('(max-width:760px)').matches)setSidebar(false)}
 return <div className={`app ${sidebar?'sidebar-open':''}`} onClick={navigate}>
 <button className="sidebar-show" aria-label="Open sidebar" aria-expanded={sidebar} aria-controls="sidebar" onClick={()=>setSidebar(true)}>»</button>
 {sidebar&&<button className="sidebar-backdrop" aria-label="Close sidebar" onClick={()=>setSidebar(false)}/>}
 <aside id="sidebar" aria-label="Sidebar" inert={!sidebar}><div className="sidebar-content stack"><div className="sidebar-top"><button className="icon-button" aria-label="Close sidebar" onClick={()=>setSidebar(false)}>«</button></div><nav aria-label="Pages">{pages.map((p,i)=><div key={p.url}>{i===1&&<div className="nav-section">Pages</div>}<a href={p.url} aria-current={current===p?'page':undefined}><span>{p.icon}</span>{p.title}</a></div>)}</nav><div className="stack" ref={setSidebarTarget}/><div className="sidebar-brand-logo"><img src="/static/files/data_files/gridiron-oracle-transparent.png" alt="Gridiron Oracle"/></div></div></aside>
 <main aria-busy="false"><div className="block-container stack"><Boundary key={url}><Suspense fallback={<div className="initial-load" role="status"><span className="spinner"/>Loading NFL data…</div>}><View key={url} sidebarTarget={sidebarTarget}/></Suspense></Boundary></div></main></div>
}
createRoot(document.getElementById('root')).render(<App/> )
