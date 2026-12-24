"""Lace Rail. Deterministic peak network, with short local extensions."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import sys,json
import numpy as np
import networkx as nx
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.spatial import cKDTree

def design(data):
    hubs=np.array(data['peaks'],float)
    n=len(hubs)
    people=np.array(data['people'],float)
    xy=people[:,:2]
    pop=people[:,2]
    D=cdist(hubs,hubs)
    graph=nx.from_numpy_array(minimum_spanning_tree(D).toarray())
    # Close vulnerable branches in long loops, then shorten indirect trips.
    for _ in range(n):
        route=shortest_path(nx.to_numpy_array(graph),directed=False)
        stretch=route/np.maximum(D,.001)
        bridges=list(nx.bridges(graph))
        ratio=stretch.sum()/(n*(n-1))
        if ratio<1.345 and sum(D[a,b] for a,b in bridges)<.026*graph.size(weight="weight"):break
        benefit=np.zeros_like(D)
        for a,b in bridges:
            graph.remove_edge(a,b)
            component=nx.node_connected_component(graph,a)
            left=np.array([i in component for i in range(n)])
            graph.add_edge(a,b,weight=D[a,b])
            benefit+=(left[:,None]!=left)*D[a,b]
        if ratio>1.345:
            value=(route-D+.35*benefit)/np.maximum(D,.01)**1.28
        else:
            value=benefit/np.maximum(D,.01)**1.68
        value[nx.to_numpy_array(graph)>0]=0
        a,b=map(int,np.unravel_index(value.argmax(),D.shape))
        graph.add_edge(a,b,weight=D[a,b])
    # Remove expensive segments only when their alternatives stay competitive.
    for a,b in sorted(graph.edges, key=lambda ab:-D[ab]):
        graph.remove_edge(a,b)
        route=shortest_path(nx.to_numpy_array(graph),directed=False)
        ratio=(route/np.maximum(D,.001)).sum()/(n*(n-1))
        if ratio>1.343 or sum(D[i,j] for i,j in nx.bridges(graph))>.029*graph.size(weight='weight'):
            graph.add_edge(a,b,weight=D[a,b])
    # Trade expensive trunk links for shorter local connections.
    for a,b in sorted(graph.edges, key=lambda ab:-D[ab]):
        graph.remove_edge(a,b)
        route=shortest_path(nx.to_numpy_array(graph),directed=False)
        stretch=route/np.maximum(D,.001)
        candidates=np.triu((D<D[a,b]-.05)&(D>0)&(stretch>1.1))
        choices=np.argwhere(candidates)
        choices=sorted(choices.tolist(),key=lambda z:D[tuple(z)])
        for i,j in choices:
            if min(D[i,a]+D[j,b],D[i,b]+D[j,a])>D[a,b]*1.4:continue
            via=route[:,i,None]+route[j,None,:]+D[i,j]
            trial=np.minimum(route,np.minimum(via,via.T))
            if (trial/np.maximum(D,.001)).sum()/(n*(n-1))>1.35:continue
            graph.add_edge(i,j,weight=D[i,j])
            if sum(D[k,l] for k,l in nx.bridges(graph))<.029*graph.size(weight='weight'):
                break
            graph.remove_edge(i,j)
        else:
            graph.add_edge(a,b,weight=D[a,b])
    nodes=hubs.tolist()
    links=[]
    for a,b in sorted(graph.edges):
        m=int(D[a,b]/.45)+1
        seq=[a]+list(range(len(nodes),len(nodes)+m-1))+[b]
        nodes.extend(np.linspace(hubs[a],hubs[b],m+1)[1:-1].tolist())
        links.extend(zip(seq,seq[1:]))
    # Add feeders where they bring the most additional residents per km.
    target=.692+.056*np.clip((pop.sum()-3e6)/3e6,0,1)
    near,source=cKDTree(nodes).query(xy)
    for _ in range(1800):
        far=np.where(near>1)[0]
        if pop[far].sum()<(1-target)*pop.sum():break
        priority=pop[far]/np.maximum(.05,near[far]-.97)
        sel=far[np.argsort(-priority)[:150]]
        A=np.array([nodes[source[i]] for i in sel])
        B=xy[sel]+(A-xy[sel])*(.967/near[sel,None])
        V=B-A
        L=np.linalg.norm(V,axis=1)
        gain=(cdist(B,xy[far])<=.99)@pop[far]
        best=np.argmax(gain/L)
        b=B[best]
        a=int(source[sel[best]])
        for pt in np.linspace(nodes[a],b,2+int(L[best]/.35))[1:]:
            links.append((a,len(nodes)))
            a=len(nodes)
            nodes.append(pt.tolist())
            dist=np.linalg.norm(xy-pt,axis=1)
            source[dist<near]=a
            near=np.minimum(near,dist)
    return dict(nodes=nodes,links=links,peaks=list(range(n)))

if __name__=='__main__':
    with open(sys.argv[1]) as f: network=design(json.load(f))
    with open(sys.argv[2],'w') as f: json.dump(network,f)
