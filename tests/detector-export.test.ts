import { describe, expect, it } from 'vitest';
import { create, fromBinary, toBinary } from '@bufbuild/protobuf';
import { ModelProtoSchema, TensorProtoSchema, ValueInfoProtoSchema } from 'onnx-buf';
import * as ort from 'onnxruntime-web/wasm';
import { exportCustomK1Onnx, exportDFineOnnx, type CustomK1Recipe, type DFineExportRecipe } from '../src/ml/detection/export';

function info(name: string, shape: number[]) {
  return create(ValueInfoProtoSchema, { name, type: { value: { case: 'tensorType', value: { elemType: 1, shape: { dim: shape.map(n => ({ value: { case: 'dimValue' as const, value: BigInt(n) } })) } } } } });
}
function tensor(name: string, shape: number[], values: number[]) {
  return create(TensorProtoSchema, { name, dataType: 1, dims: shape.map(BigInt), floatData: values });
}
function fixture() {
  const model = create(ModelProtoSchema, {
    irVersion: 8n, opsetImport: [{ domain: '', version: 17n }],
    graph: {
      name: 'complete-detection-parameter-substitution-regression',
      input: [info('images', [1, 2])], output: [info('logits', [1, 2]), info('boxes', [1, 4]), info('features', [1, 2])],
      initializer: [
        tensor('frozen.backbone', [2, 2], [2, 0, 0, 3]),
        tensor('class.weight', [2, 2], [1, 0, 0, 1]), tensor('class.bias', [2], [0, 0]),
        tensor('bbox.weight', [2, 4], [1, 0, 0, 0, 0, 1, 0, 0]), tensor('bbox.bias', [4], [0, 0, 1, 1]),
      ],
      node: [
        { name: 'backbone', opType: 'MatMul', input: ['images', 'frozen.backbone'], output: ['features'] },
        { name: 'classifier', opType: 'Gemm', input: ['features', 'class.weight', 'class.bias'], output: ['logits'] },
        { name: 'localization', opType: 'Gemm', input: ['features', 'bbox.weight', 'bbox.bias'], output: ['boxes'] },
      ],
    },
  });
  const recipe: DFineExportRecipe = {
    schemaVersion: 1, id: 'dfine-nano-coco-final-head-v1',
    input: { name: 'images', shape: [1, 2] }, outputs: [{ name: 'logits', shape: [1, 2] }, { name: 'boxes', shape: [1, 4] }],
    parameters: [
      { parameter: 'class.weight', initializers: ['class.weight'], shape: [2, 2] },
      { parameter: 'class.bias', initializers: ['class.bias'], shape: [2] },
      { parameter: 'bbox.weight', initializers: ['bbox.weight'], shape: [2, 4] },
      { parameter: 'bbox.bias', initializers: ['bbox.bias'], shape: [4] },
    ],
  };
  const updates = {
    'class.weight': { shape: [2, 2], data: new Float32Array([1, 2, 3, 4]) },
    'class.bias': { shape: [2], data: new Float32Array([0.1, -0.2]) },
    'bbox.weight': { shape: [2, 4], data: new Float32Array([0.1, 0, 0.2, 0, 0, 0.1, 0, 0.2]) },
    'bbox.bias': { shape: [4], data: new Float32Array([0.1, 0.2, 0.3, 0.4]) },
  };
  return { model, recipe, updates, bytes: toBinary(ModelProtoSchema, model) };
}

// A structural fixture only. No K=1 inference or optimizer trial in CI.
function customFixture() {
  const parameters = [128, 128, 132, 1].flatMap((width, i) => ['weight', 'bias'].map((kind, j) => {
    const layer = i === 3 ? 'class_embed.2' : 'bbox_embed.2.layers.' + i;
    const parameter = 'model.decoder.' + layer + '.' + kind;
    const initializers = ['base.' + parameter];
    if (i === 3 && j === 1) initializers.push('base.' + layer + '.' + kind);
    return { parameter, shape: j ? [width] : [width, 128], initializers };
  }));
  const recipe: CustomK1Recipe = {
    id: 'dfine-nano-custom-k1-v1', schemaVersion: 1, classes: 1, classIds: ['tile'], parameters,
    input: { name: 'images', shape: [1, 3, 640, 640] },
    outputs: [{ name: 'logits', shape: [1, 300, 1] }, { name: 'boxes', shape: [1, 300, 4] }],
  };
  const updates = Object.fromEntries(parameters.map(({ parameter, shape }) =>
    [parameter, { shape, data: new Float32Array(shape.reduce((a, b) => a * b, 1)).fill(0.25) }]));
  const model = create(ModelProtoSchema, {
    irVersion: 8n, opsetImport: [{ domain: '', version: 17n }],
    graph: {
      input: [info('images', recipe.input.shape)], output: recipe.outputs.map(o => info(o.name, o.shape)),
      initializer: [tensor('fixed', [1], [1]), ...parameters.flatMap(p => p.initializers.map(n =>
        tensor(n, p.shape, Array(updates[p.parameter].data.length).fill(0))))],
      node: [{ opType: 'Identity', input: parameters.flatMap(p => p.initializers), output: ['logits'] }],
    },
  });
  return { recipe, updates, model,
    exportModel: () => exportCustomK1Onnx(toBinary(ModelProtoSchema, model), recipe, updates, ['tile']) };
}

describe('isolated custom detector export', () => {
  it('retains fixed tensors, binds both aliases and records the column ID', () => {
    const { exportModel } = customFixture();
    const model = fromBinary(ModelProtoSchema, exportModel());
    expect(model.graph!.initializer[0].floatData).toEqual([1]);
    for (const item of model.graph!.initializer.slice(1)) expect(new Float32Array(item.rawData.slice().buffer).every(n => n === 0.25)).toBe(true);
    expect(model.metadataProps.find(p => p.key === 'ovb.classIds')?.value).toBe('["tile"]');
    expect(model.metadataProps.find(p => p.key === 'ovb.recipe')?.value).toBe('dfine-nano-custom-k1-v1');
  });

  it('rejects missing aliases, invented bindings and incorrect class order', () => {
    const { recipe, exportModel } = customFixture();
    recipe.classIds = ['other'];
    expect(exportModel).toThrow(/interface/);
    recipe.classIds = ['tile'];
    recipe.parameters[7].initializers.pop();
    expect(exportModel).toThrow(/initializer map/);
    recipe.parameters[7].initializers.push('fixed');
    expect(exportModel).toThrow(/eight/);
  });

  it('rejects extra outputs, wrong opset and external values', () => {
    const { model, exportModel } = customFixture();
    model.graph!.output.push(info('prefix', [1, 300, 128]));
    expect(exportModel).toThrow(/graph/);
    model.graph!.output.pop();
    model.opsetImport[0].version = 18n;
    expect(exportModel).toThrow(/graph/);
    model.opsetImport[0].version = 17n;
    model.graph!.initializer[0].dataLocation = 1;
    expect(exportModel).toThrow(/External/);
  });
});

describe('complete detector ONNX export', () => {
  it('runs updated classification and localization with frozen weights in a fresh runtime', async () => {
    const { bytes, recipe, updates } = fixture();
    const exported = exportDFineOnnx(bytes, recipe, updates);
    const parsed = fromBinary(ModelProtoSchema, exported);
    expect(parsed.graph!.input.map(x => x.name)).toEqual(['images']);
    expect(parsed.graph!.output.map(x => x.name)).toEqual(['logits', 'boxes']);
    const before = fromBinary(ModelProtoSchema, bytes);
    expect(parsed.graph!.initializer.find(x => x.name === 'frozen.backbone')).toEqual(before.graph!.initializer[0]);
    expect(parsed.graph!.node).toEqual(before.graph!.node);
    expect(before.graph!.output).toHaveLength(3);
    expect(before.graph!.initializer.find(x => x.name === 'class.weight')!.floatData).toEqual([1, 0, 0, 1]);
    ort.env.wasm.numThreads = 1;
    const session = await ort.InferenceSession.create(exported, { executionProviders: ['wasm'] });
    try {
      const output = await session.run({ images: new ort.Tensor('float32', new Float32Array([2, 4]), [1, 2]) });
      expect(output.logits.type).toBe('float32');
      expect(output.boxes.type).toBe('float32');
      expect(Array.from(output.logits.data as Float32Array)).toEqual([expect.closeTo(40.1, 4), expect.closeTo(55.8, 4)]);
      expect(Array.from(output.boxes.data as Float32Array)).toEqual([expect.closeTo(0.5, 5), expect.closeTo(1.4, 5), expect.closeTo(1.1, 5), expect.closeTo(2.8, 5)]);
    } finally { await session.release(); }
  });

  it('rejects missing, extra, nonfinite, or incorrectly shaped trained tensors', () => {
    const { bytes, recipe, updates } = fixture();
    const missing = { ...updates } as Record<string, typeof updates['class.bias']>;
    delete missing['class.bias'];
    expect(() => exportDFineOnnx(bytes, recipe, missing)).toThrow(/parameter/i);
    expect(() => exportDFineOnnx(bytes, recipe, { ...updates, unexpected: updates['class.bias'] })).toThrow(/parameter/i);
    expect(() => exportDFineOnnx(bytes, recipe, { ...updates, 'class.bias': { shape: [2], data: new Float32Array([NaN, 0]) } })).toThrow(/finite/i);
    expect(() => exportDFineOnnx(bytes, recipe, { ...updates, 'class.weight': { shape: [4], data: new Float32Array(4) } })).toThrow(/shape/i);
  });

  it('rejects incomplete models and conflicting mappings instead of exporting a partial artifact', () => {
    const { bytes, model, recipe, updates } = fixture();
    model.graph!.initializer[0].externalData = [{ $typeName: 'onnx.StringStringEntryProto', key: 'location', value: 'unavailable.bin' }];
    expect(() => exportDFineOnnx(toBinary(ModelProtoSchema, model), recipe, updates)).toThrow(/external/i);
    expect(() => exportDFineOnnx(bytes, { ...recipe, parameters: recipe.parameters.map((p, i) => i === 0 ? { ...p, initializers: ['missing.weight'] } : p) }, updates)).toThrow(/initializer/i);
    expect(() => exportDFineOnnx(bytes, { ...recipe, parameters: recipe.parameters.map((p, i) => i === 1 ? { ...p, initializers: ['class.weight'] } : p) }, updates)).toThrow(/mapping|initializer/i);
    expect(() => exportDFineOnnx(bytes, { ...recipe, input: { name: 'not-images', shape: [1, 2] } }, updates)).toThrow(/input/i);
    expect(() => exportDFineOnnx(bytes, { ...recipe, outputs: [{ name: 'logits', shape: [1, 80] }, recipe.outputs[1]] }, updates)).toThrow(/output/i);
  });

  it('writes every explicitly mapped shared alias without mutating other frozen weights', () => {
    const { model, recipe, updates } = fixture();
    model.graph!.initializer.push(tensor('class.bias.alias', [2], [0, 0]));
    recipe.parameters[1].initializers.push('class.bias.alias');
    const output = fromBinary(ModelProtoSchema, exportDFineOnnx(toBinary(ModelProtoSchema, model), recipe, updates));
    const get = (name: string) => output.graph!.initializer.find(x => x.name === name)!;
    expect(get('class.bias.alias').rawData).toEqual(get('class.bias').rawData);
    expect(get('class.bias').floatData).toEqual([]);
    expect(get('frozen.backbone').floatData).toEqual([2, 0, 0, 3]);
  });
});
