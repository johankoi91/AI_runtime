"""Audit power, sustained load, quality and device memory from full trials."""
from . import CaptureCase
import verify_realtime
import verify_device_energy
import verify_voiceflow_holdout


class Measurements(CaptureCase):
    def test_power_against_sampling_windows(self):
        for kind in ('energy','batch','ane'):
            self.assertTrue(verify_device_energy.audit(self.gaps,kind))
        batch=self.capture('batch')['runs']
        for r in batch:
            if r['policy']!='idle':
                self.assertEqual(r['checked'],r['calls']*r['width']*640)
                if r['qualified']:self.assertEqual(r['violations']+r['nonfinite'],0)
        self.assertTrue(any(not x['qualified'] for x in batch if x['policy']=='coreml'))
    def test_soak_and_capacity(self):
        d=self.capture('soak')
        verify_realtime.verify(d)
        self.assertEqual((d['seconds'],d['sessions'],d['summary']['frames']),(3600,32,11520000))
        self.assertEqual(d['memory']['observation_slots'],64)
        for run in self.capture('capacity').values():
            verify_realtime.verify(run)
    def test_quality_and_reserved_inputs(self):
        self.assertEqual(len(self.capture('corpus')),3)
        for pair in self.capture('quality').values():
            self.assertEqual(len(pair['cases']),12)
            self.assertEqual(len(pair['events']),16)
            self.assertLessEqual(pair['max_scalar_error'],pair['tolerance'])
            self.assertLessEqual(pair['max_repair_error'],pair['tolerance'])
        a=self.capture('holdout-2')
        verify_voiceflow_holdout.verify(a)
        self.assertNotEqual(a['seed'],self.capture('holdout')['seed'])
        for r in self.capture('paired').values():
            self.assertTrue(r['recovery']['accuracy_passed'])
    def test_compute_memory_and_ui(self):
        pressure=self.capture('pressure')
        self.assertEqual(len(pressure['runs']),pressure['rounds']*40)
        for r in pressure['runs']:
            self.assertEqual(r['timely']+r['missed'],pressure['frames'])
            self.assertEqual(r['accuracy_pass'],r['max_abs']<=pressure['tolerance'])
        d=self.read('final-stage.json')
        u=d['check-controls']
        self.assertGreater(u['memory_pressure_bytes'],0)
        self.assertEqual(u['memory_pressure_bytes'],u['memory_pressure_read_bytes']+u['memory_pressure_write_bytes'])
        self.assertEqual(u['memory_pressure_frames'],sum(u['memory_pressure_'+k] for k in ('enhanced','fallback','missing')))
        self.assertEqual(d['check-monitor']['output_clock'],'AudioUnit')
        self.assertTrue(d['check-monitor']['muted_check'])
        self.assertGreater(d['check-monitor']['played'],0)
