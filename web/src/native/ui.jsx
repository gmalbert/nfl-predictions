import { Children, cloneElement, isValidElement, useId, useState } from 'react'
import { DataTable, Plot as Chart, Nodes } from '../views.jsx'
import { downloadCsv } from './data.js'
export function Table({rows = [], columns, height = 440, config = {}, styles = []}) {
  columns ??= Object.keys(rows[0] ?? {})
  return <DataTable node={{rows: rows.map(row => Array.isArray(row) ? row : columns.map(key => row[key])), columns, height, config, styles, indexes: []}} />
}
export function Plot({data,layout,figure}) { return <Chart figure={figure ?? {data,layout}} /> }
export function Tabs({tabs}) {
  const [active,setActive] = useState(0); const id = useId()
  return <div className="tabs"><div className="tab-list" role="tablist">{tabs.map((tab,i) => <button key={tab.label} role="tab" id={`${id}-${i}`} aria-controls={`${id}-panel`} aria-selected={active===i} onClick={()=>setActive(i)}>{tab.label}</button>)}</div><div className="stack" role="tabpanel" id={`${id}-panel`} aria-labelledby={`${id}-${active}`}>{tabs[active]?.content}</div></div>
}
export function Metric({label,value,delta}) { return <div className="metric"><span>{label}</span><strong>{value}</strong>{delta != null && <small>{delta}</small>}</div> }
export function Alert({children,tone='info'}) { return <div className={`alert ${tone}`} role={tone==='error'?'alert':undefined}>{children}</div> }
export function Download({rows,filename,children}) {return <button className="button" onClick={()=>downloadCsv(rows,filename)}>{children ?? 'Download CSV'}</button>}
export function Field({label,children}) {
  const id=useId(), elements=Children.toArray(children), input=elements.find(child=>isValidElement(child)&&child.type==='input')
  if(input && ['number','range'].includes(input.props.type)) {
    const props=input.props, kind=props.type==='range'?'slider':'number'
    return <Nodes nodes={[{type:'widget',kind,id,label,value:Number(props.value),min:props.min==null?undefined:Number(props.min),max:props.max==null?undefined:Number(props.max),step:props.step==null?undefined:Number(props.step),disabled:props.disabled}]} actions={{event:(_id,value)=>props.onChange?.({target:{value:String(value)}})}} />
  }
  return <div className="widget"><label htmlFor={id}>{label}</label>{elements.map((child,index)=>isValidElement(child)&&['input','select','textarea'].includes(child.type)?cloneElement(child,{id:child.props.id??id,key:child.key??index}):child)}</div>
}
export function MultiSelect({label,options,value=[],onChange,maxSelections,help}) {
  const id=useId()
  return <Nodes nodes={[{type:'widget',kind:'multiselect',id,label,options,value:value.map(item=>options.indexOf(item)).filter(index=>index>=0),max_selections:maxSelections,help}]} actions={{event:(_id,indices)=>onChange(indices.map(index=>options[index]))}} />
}
export function Footer() {return <footer style={{textAlign:'center',padding:'20px 0',borderTop:'1px solid #e0e0e0',marginTop:40}}><p>Powered by <a href="https://www.betting-oracle.com" target="_blank" rel="noreferrer">Betting Oracle</a></p><p className="caption">Sports Prediction Analytics</p><a href="https://www.betting-oracle.com"><img src="https://raw.githubusercontent.com/gmalbert/betting-oracle/main/data_files/logo.png" alt="Betting Oracle Logo" height="60" /></a></footer>}
