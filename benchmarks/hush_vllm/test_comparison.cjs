const {chromium}=require(process.env.PLAYWRIGHT_MODULE || "playwright");
const assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
async function run(){
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try{
    for(const width of [1440,390]){
      const page=await browser.newPage({viewport:{width,height:940},offline:true});
      const errors=[];
      page.on("pageerror",e=>errors.push(e.message));
      await page.goto(pathToFileURL(process.argv[2]).href);
      const count=await page.evaluate(()=>{
        const get=id=>document.getElementById(id);
        const change=(id,v)=>{get(id).value=v;get(id).dispatchEvent(new Event("change"))};
        const data=JSON.parse(get("data").textContent);
        let checked=0;
        for(let round=0;round<=3;++round){
          change("round",round);
          for(const opt of get("metric").options){
            change("metric",opt.value);
            for(let i=-1;i<7;++i){
              change("stage",i);
              if(get("timeline").children.length!==7)throw Error("timeline");
              for(const [id,n] of [["comparison",4],["native",2],["delivery",4]]){
                const rows=get(id).querySelectorAll("tbody tr");
                if(rows.length!==n || /NaN|undefined/.test(get(id).textContent))throw Error(id);
                if(id==="delivery")continue;
                rows.forEach((r,j)=>{
                  const series=id==="comparison"?data.runs[j]:j?data.native:data.runs[2];
                  for(const [k,col,digits] of [["enhanced_pct",1,3],["cpu_ms_per_audio_s",4,2]]){
                    const values=series.map(s=>s.values[i+1][k]);
                    const v=round?values[round-1]:values.sort((a,b)=>a-b)[1];
                    const actual=Number.parseFloat(r.cells[col].textContent.replaceAll(",",""));
                    if(!(Math.abs(actual-v)<=.501*10**(-digits)))throw Error(id+" "+k+" "+actual+" / "+v);
                  }
                });
              }
              if(document.documentElement.scrollWidth>innerWidth+1)throw Error("overflow");
              ++checked;
            }
          }
        }
        return checked;
      });
      assert.equal(count,128);
      await page.locator("#timeline button").nth(3).click({timeout:3000});
      assert.equal(await page.locator("#stage").inputValue(),"3");
      assert.deepEqual(errors,[]);
      console.log(width,count,"combinations and peak navigation OK");
      await page.close();
    }
  }finally{await browser.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1;});
