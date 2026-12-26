import unittest
from rag import *
class TestRag(unittest.TestCase):
 def setUp(self):self.docs,self.q=fixture();self.r=Retrieve(self.docs)
 def test_unique_and_split(self):
  self.assertEqual(len(self.docs),72);self.assertEqual(len(self.q),120)
  self.assertFalse({x['entity'] for x in self.q if x['split']=='dev'}&{x['entity'] for x in self.q if x['split']=='test'})
 def test_grounded_correct(self):
  q=self.q[0];d=self.r.retrieve(q['question'],'hybrid');ans=deterministic(q['question'],d);self.assertTrue(correct(q,guard(q['question'],d,ans)[0]))
 def test_bad_citation(self):self.assertEqual(guard(self.q[0]['question'],self.docs,{'answers':['nonsense'],'citations':['DOC-00#P00']})[0],abstain())
 def test_wrong_value_or_entity(self):
  q=self.q[0];v=self.docs[3];self.assertEqual(guard(q['question'],[v],{'answers':[v['fields']['반납 장소']],'citations':[v['id']]})[0],abstain())
 def test_unknown(self):
  q=self.q[4];self.assertEqual(deterministic(q['question'],self.docs),abstain());self.assertEqual(guard(q['question'],self.docs,{'answers':['100'],'citations':[self.docs[0]['id']]})[0],abstain())
 def test_duplicate_json(self):self.assertIsNone(parse_model('{"answers":[],"answers":[],"citations":[]}'))
 def test_two_evidence(self):
  q=self.q[3];self.assertEqual(deterministic(q['question'],[self.docs[1]]),abstain());self.assertTrue(correct(q,deterministic(q['question'],self.docs)))
if __name__=='__main__':unittest.main()
