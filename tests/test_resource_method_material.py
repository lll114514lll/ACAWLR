from ACAWLR.standalone.compare_area2_resource_methods import markdown_blocks


def test_material_preserves_updated_total_and_does_not_invent_body_parts():
    text = ('# Updated\n\n## Area1\n\n'
            '| Body | Metal |\n| --- | --- |\n'
            '| I | Unassigned |\n| Current total | 5295.72 |\n\n'
            'Archived Area2 uses different geometry.\n')
    blocks = markdown_blocks(text)
    assert blocks[0] == ('title', 'Updated')
    assert blocks[1] == ('heading', 'Area1')
    assert blocks[2] == ('table', ('', ['Body', 'Metal'],
                                  [['I', 'Unassigned'], ['Current total', '5295.72']]))
    assert blocks[3] == ('paragraph', 'Archived Area2 uses different geometry.')
