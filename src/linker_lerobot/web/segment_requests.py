"""Bounded request coordination; foreground seeks preempt obsolete prefetch work."""

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Condition, Event


@dataclass(eq=False)
class Ticket:
    client: str
    generation: int
    prefetch: bool
    cancelled: Event = field(default_factory=Event)


class SegmentRequests:
    def __init__(self, shutdown):
        self.shutdown = shutdown
        self.condition = Condition()
        self.clients = OrderedDict()
        self.tickets = []
        self.waiting = []
        self.active = None

    @contextmanager
    def register(self, client, generation, prefetch):
        with self.condition:
            if self.shutdown.is_set() or generation < self.clients.get(client, -1):
                raise InterruptedError("播放请求已过期")
            if len(self.tickets) >= 32:
                raise RuntimeError("播放请求过多，请稍后重试")
            self.clients[client] = generation
            self.clients.move_to_end(client)
            for old in self.tickets:
                if old.client == client and old.generation < generation:
                    old.cancelled.set()
            if not prefetch and self.active is not None and self.active.prefetch:
                self.active.cancelled.set()
            while len(self.clients) > 32:
                stale, _ = self.clients.popitem(last=False)
                for old in self.tickets:
                    if old.client == stale:
                        old.cancelled.set()
            ticket = Ticket(client, generation, prefetch)
            self.tickets.append(ticket)
            self.condition.notify_all()
        try:
            yield ticket
        finally:
            with self.condition:
                self.tickets.remove(ticket)
                self.condition.notify_all()

    def cancelled(self, ticket):
        return self.shutdown.is_set() or ticket.cancelled.is_set()

    @contextmanager
    def encode(self, ticket):
        with self.condition:
            self.waiting.append(ticket)
            try:
                while True:
                    if self.cancelled(ticket):
                        raise InterruptedError("播放位置已变化")
                    eligible = [t for t in self.waiting if not self.cancelled(t)]
                    first = min(eligible, key=lambda t: t.prefetch, default=None)
                    if self.active is None and first is ticket:
                        self.active = ticket
                        break
                    self.condition.wait(0.05)
            finally:
                self.waiting.remove(ticket)
        try:
            yield
        finally:
            with self.condition:
                self.active = None
                self.condition.notify_all()

    def cancel(self, client):
        with self.condition:
            for ticket in self.tickets:
                if ticket.client == client:
                    ticket.cancelled.set()
            self.condition.notify_all()
