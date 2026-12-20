// DOM and canvas simulation for the private page emitted by compare.py.
// The Python tests verify PNG bytes. This test covers panel selection, modes and navigation.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const page = fs.readFileSync(process.argv[2],"utf8");
const code = page.split("<script>")[1].split("</script>")[0];
class Element {
  constructor(){
    this.children=[];
    this.selectedIndex=0;
    this.style={};
    this.value="0";
  }
  add(x){this.children.push(x)}
  getBoundingClientRect(){return {top:0,left:0,width:500,height:500}}
  getContext(){return this}
  drawImage(img){assert.equal(img.width,this.width);assert.equal(img.height,this.height)}
  createImageData(w,h){return {data:new Uint8ClampedArray(w*h*4)}}
  getImageData(x,y,w,h){
    const frame=this.createImageData(w,h);
    frame.data.set([130,3,255,255]);
    return frame;
  }
  putImageData(image){
    this.result=Array.from(image.data.slice(0,8));
    assert.equal(image.data.length,this.width*this.height*4);
  }
}
class Image{
  set src(s){
    assert(s.startsWith("data:image/png;base64,iVBOR"));
    const bytes=Buffer.from(s.split(",")[1],"base64");
    this.width=bytes.readUInt32BE(16);
    this.height=bytes.readUInt32BE(20);
    this.onload();
  }
}
const ids=Array.from(page.matchAll(/\bid=["'](\w+)["']/g),m=>m[1]);
const dom=Object.fromEntries(ids.map(id=>[id,new Element()]));
const document={getElementById:k=>dom[k], createElement:()=>new Element()};
const context={document, Image, Option:class {}};
vm.runInNewContext(code,context);
async function check(){
  let checks=0;
  assert.ok([2,6].includes(dom.area.children.length));
  for(let i=0;i<dom.area.children.length;i++){
    dom.area.selectedIndex=i;
    await dom.area.onchange();
    assert(dom.sub.textContent.includes("evaluated"));
    assert.equal(dom.c0.width,dom.c1.width);
    dom.mode.selectedIndex=0;
    for(let k=0;k<5;k++){
      dom.left.selectedIndex=k;
      dom.right.selectedIndex=4-k;
      dom.mode.selectedIndex=0;dom.mode.onchange();
      assert.deepEqual(dom.c0.result,[125,125,125,255,201,215,222,255]);
      dom.c0.onpointermove({clientX:0,clientY:0});
      assert(dom.readout.textContent.includes(k?"130 / 255":"marked"));
      dom.mode.selectedIndex=1;dom.mode.onchange();
      assert.equal(dom.c0.result[0]===125,k===0);
      dom.swap.onclick();
      assert.equal(dom.left.selectedIndex,4-k);
      dom.zoom.value="2";dom.zoom.onchange();
      assert.equal(dom.c0.style.width,2*dom.c0.width+"px");
      dom.p0.scrollTop=50;dom.p0.onscroll();
      assert.equal(dom.p1.scrollTop,50);
      checks++;
    }
  }
  console.log("Checked",checks,"panel choices in both modes.");
}
check().catch(e=>{console.error(e);process.exitCode=1});
