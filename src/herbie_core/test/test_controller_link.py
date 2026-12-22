import os

import pytest

from herbie_core.controller_link import ControllerLink


class Rig:
    """A FIFO in place of the hidraw device, and a clock set by hand."""

    def __init__(self, tmp_path):
        self.path = str(tmp_path / "hidraw")
        os.mkfifo(self.path)
        self.t = 100.0
        self.present = True
        self.link = ControllerLink("DualSense", 0.3, clock=lambda: self.t,
                                   find=lambda name: self.path if self.present else None)
        self.w = os.open(self.path, os.O_RDWR | os.O_NONBLOCK)

    def check(self, dt, reports=0):
        self.t += dt
        for _ in range(reports):
            os.write(self.w, b"\x01" * 10)
        return self.link.alive()


@pytest.fixture
def rig(tmp_path):
    r = Rig(tmp_path)
    yield r
    r.link.close()
    if r.w is not None:
        os.close(r.w)


def test_alive_while_reports_arrive_and_dead_after_the_timeout(rig):
    assert rig.check(0.0) is False              # opened, nothing received yet
    for _ in range(20):
        assert rig.check(0.05, reports=34) is True
    assert rig.check(0.25) is True
    assert rig.check(0.10) is False             # 0.35 s without a report
    assert "no reports" in rig.link.error
    assert rig.check(0.05, reports=1) is True


def test_unplugged_then_back(rig):
    rig.check(0.0)
    assert rig.check(0.05, reports=1) is True
    os.close(rig.w)
    rig.w = None
    rig.present = False
    assert rig.check(0.05) is False
    assert rig.link.fd is None
    assert rig.check(1.0) is False
    assert "no controller" in rig.link.error
    rig.present = True
    rig.w = os.open(rig.path, os.O_RDWR | os.O_NONBLOCK)
    assert rig.check(1.0, reports=0) is False
    assert rig.check(0.05, reports=1) is True


def test_no_permission_is_dead_with_the_reason():
    def refuse(name):
        return "/nonexistent/hidraw"
    link = ControllerLink("DualSense", find=refuse)
    assert link.alive() is False
    assert "cannot open" in link.error
