"""State admission failures must not partially release another live request."""
import pytest
from shifter.recipes.types.cuda.execution import SequenceResources

class Program:
    def __init__(self):self.live=set();self.releases=[]
    def reserve(self):
        for s in range(2):
            if s not in self.live:self.live.add(s);return s
        return -1
    def release(self,s):self.releases.append(s);self.live.remove(s)
    def frontiers(self):return [0,0]

@pytest.mark.parametrize('count',(-1,True,1.5,'1'))
def test_invalid_reservation_is_rejected_without_mutation(count):
    p=Program();r=SequenceResources(p,2,128,64)
    with pytest.raises(ValueError):r.reserve(count)
    assert not p.live

@pytest.mark.parametrize('slots',([0,0],[0,3],[0,False],[0,1.5]))
def test_invalid_release_preserves_all_leases(slots):
    p=Program();r=SequenceResources(p,2,128,64)
    assert r.reserve(2)==[0,1]
    with pytest.raises(ValueError):r.release(slots)
    assert p.live=={0,1}
    assert p.releases==[]
    assert r.statistics()['leased']==2

def test_capacity_failure_and_successful_reuse():
    p=Program();r=SequenceResources(p,2,128,64)
    assert r.reserve(1)==[0]
    assert r.reserve(2)==[]
    assert p.live=={0}
    r.release([0])
    assert r.reserve(2)==[0,1]
    r.release([1,0])
    assert r.statistics()['leased']==0
