/* Looping clips hold their last frame for a moment before they start again. */
(function(){
  var HOLD=1500;
  [].forEach.call(document.querySelectorAll('video[loop]'),function(v){
    v.loop=false; v.removeAttribute('loop');
    var timer=null;
    v.addEventListener('ended',function(){
      clearTimeout(timer);
      timer=setTimeout(function(){
        if(!v.ended) return;                         /* the reader scrubbed or switched the clip during the hold */
        var r=v.getBoundingClientRect(), seen=r.bottom>0&&r.top<window.innerHeight;
        v.currentTime=0;
        if(seen){ var p=v.play(); if(p&&p.catch) p.catch(function(){}); }
      },HOLD);
    });
  });
})();
