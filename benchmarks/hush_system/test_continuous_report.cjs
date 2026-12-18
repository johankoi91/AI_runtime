// Exercise the exact report generated from the verified series, offline.
const {chromium}=require(process.env.PLAYWRIGHT_MODULE || "playwright");
const assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
async function run(){
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try{
    for(const width of [1440,390]){
      const page=await browser.newPage({viewport:{width,height:900},offline:true});
      const errors=[];
      page.on("pageerror",e=>errors.push(e.message));
      await page.goto(pathToFileURL(path.resolve(process.argv[2])).href);
      const tests=await page.evaluate(()=>{
        const get=id=>document.getElementById(id);
        const change=(id,value)=>{
          get(id).value=String(value);
          get(id).dispatchEvent(new Event("change"));
        };
        let checks=0;
        const data=JSON.parse(get("data").textContent);
        for(const round of [1,2,3]){
          change("round",round);
          for(const o of get("metric").options){
            change("metric",o.value);
            for(let i=-1;i<11;++i){
              change("stage",i);
              if(get("timeline").children.length!==11)throw Error("timeline");
              for(const table of ["comparison","devices","delivery"]){
                if(get(table).querySelectorAll("tbody tr").length!==2 ||
                   /NaN|undefined/.test(get(table).textContent))throw Error(table);
              }
              const cpu=data.rounds[round-1][0][i+1].cpu_ms_per_audio_s;
              if(!get("comparison").textContent.includes(cpu.toFixed(2)))throw Error("CPU value");
              if(document.documentElement.scrollWidth>innerWidth+1)throw Error("overflow");
              ++checks;
            }
          }
        }
        return checks;
      });
      assert.equal(tests,108);
      await page.locator("#timeline button").nth(7).click({timeout:3000});
      assert.equal(await page.locator("#stage").inputValue(),"7");
      assert.deepEqual(errors,[]);
      console.log(width,tests,"settings; fault navigation OK");
      await page.close();
    }
  }finally{await browser.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1;});
