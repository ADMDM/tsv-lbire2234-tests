"""Regression checks for relocation, source identity and protected outputs."""
from pathlib import Path
import json
import subprocess
import sys
from unittest.mock import patch
import numpy as np
import pytest
import lancer
from corridor_geometry import train_guard
from map_view import along_path


def config(tmp_path):
    source=tmp_path/'video.mp4'
    source.write_bytes(b'synthetic-source-for-identity-only')
    model=tmp_path/'rails.pt'
    model.write_bytes(b'synthetic-checkpoint-for-identity-only')
    job={'video_id':'test','source':'video.mp4','source_sha256':lancer.sha(source),
         'new_predictions':True,'detect_objects':False,'rails_result':'rails', 'output':'resultat'}
    data={'schema_version':1,'rail_checkpoint':'rails.pt','videos':[job]}
    path=tmp_path/'projet.local.json'
    path.write_text(json.dumps(data))
    return path,data


def test_relative_config_and_selected_source(tmp_path):
    path,_=config(tmp_path)
    assert lancer.execute(path,'check',['test'])['videos']==['test']
    with pytest.raises(ValueError,match='inconnu'):
        lancer.execute(path,'check',['other'])


def test_source_modified_blocks_all_processing(tmp_path):
    path,_=config(tmp_path)
    (tmp_path/'video.mp4').write_bytes(b'changed')
    with patch.object(lancer.subprocess,'run') as run:
        with pytest.raises(ValueError,match='modifiée'):
            lancer.execute(path,'all')
        run.assert_not_called()
    assert not (tmp_path/'rails').exists()


def test_incomplete_stage_not_overwritten(tmp_path):
    path,_=config(tmp_path)
    out=tmp_path/'rails';out.mkdir()
    marker=out/'SOURCE_ET_PARAMETRES.json'
    marker.write_text(json.dumps({'status':'running'}))
    with pytest.raises(ValueError,match='incomplète'):
        lancer.execute(path,'predictions')
    assert json.loads(marker.read_text())=={'status':'running'}


def test_complete_identical_rail_stage_reused_without_objects(tmp_path):
    path,data=config(tmp_path)
    out=tmp_path/'rails';out.mkdir()
    (out/'SOURCE_ET_PARAMETRES.json').write_text(json.dumps({
        'status':'complete','source_sha256':data['videos'][0]['source_sha256'],
        'checkpoint_sha256':lancer.sha(tmp_path/'rails.pt')}))
    with patch.object(lancer.subprocess,'run') as run:
        assert lancer.execute(path,'predictions')['status']=='complete'
        run.assert_not_called()


def test_duplicate_video_ids_rejected(tmp_path):
    path,data=config(tmp_path)
    data['videos'].append(data['videos'][0]);path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='uniques'):
        lancer.execute(path,'check')


def test_dispatch_uses_existing_relocated_programs():
    assert all((lancer.SRC/path).is_file() for path,_ in lancer.COMMANDS.values())
    result=subprocess.run([sys.executable,str(lancer.ROOT/'lancer.py'),'--help'],capture_output=True,text=True)
    assert result.returncode==0 and 'entrainer-objets' in result.stdout


def test_train_review_is_not_a_global_class_exclusion():
    corridor=np.ones((20,30),dtype=bool)
    obj={'class_name':'train','confidence_score':.2,'mask':corridor.copy()}
    assert train_guard(obj,corridor)['quarantine']
    obj['confidence_score']=.9
    assert not train_guard(obj,corridor)['quarantine']
    obj.update(class_name='person',confidence_score=.2)
    assert not train_guard(obj,corridor)['quarantine']


def test_route_interpolation_follows_bend():
    assert along_path([(0,0),(10,0),(10,10)],.75)==(10,5)
