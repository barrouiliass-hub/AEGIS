"""A* uses f=g+h to route around the blocked center in six steps."""
from heapq import heappop,heappush

start,goal=(1,0),(1,4)
blocked={(1,2)}
open_nodes=[(4,0,start,[start])]
best={start:0}
while open_nodes:
    estimate,spent,cell,path=heappop(open_nodes)
    if spent!=best[cell]:continue
    print('expand',cell,'g',spent,'f',estimate)
    if cell==goal:
        print('route',path);assert len(path)-1==6;break
    row,col=cell
    for r,c in ((row+1,col),(row-1,col),(row,col+1),(row,col-1)):
        neighbor=(r,c)
        if 0<=r<3 and 0<=c<5 and neighbor not in blocked and spent+1<best.get(neighbor,100):
            best[neighbor]=spent+1
            heuristic=abs(r-goal[0])+abs(c-goal[1])
            heappush(open_nodes,(spent+1+heuristic,spent+1,neighbor,path+[neighbor]))
