// Static comparison of the embedded FP32 backbone format from prepare_model.py.
// Never instantiate a session or follow external tensor references.
import { fromBinary } from '@bufbuild/protobuf';
import { ModelProtoSchema, type TensorProto } from 'onnx-buf';
import { isDeepStrictEqual } from 'node:util';

// Compare decoded FP32 values even if one protobuf uses float_data instead of raw_data.
function fp32(tensor: TensorProto) {
  const raw = tensor.rawData;
  const count = raw?.length ? raw.length / 4 : tensor.floatData.length;
  if (tensor.dataType !== 1 || tensor.externalData.length || tensor.dataLocation !== 0 || tensor.segment ||
      tensor.int32Data.length || tensor.int64Data.length || tensor.uint64Data.length ||
      tensor.doubleData.length || tensor.stringData.length ||
      (raw?.length && tensor.floatData.length) || !Number.isSafeInteger(count) || count === 0 ||
      tensor.dims.some(d => d <= 0n) || tensor.dims.reduce((n, d) => n * d, 1n) !== BigInt(count)) {
    throw new Error('Expected embedded FP32 initializers');
  }
  const view = raw?.length ? new DataView(raw.buffer, raw.byteOffset, raw.byteLength) : null;
  const values = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const value = view ? view.getFloat32(4 * i, true) : tensor.floatData[i];
    if (!Number.isFinite(value)) throw new Error('Non-finite initializer');
    values[i] = value;
  }
  return values;
}

function parts(bytes: Uint8Array) {
  const { graph, irVersion, opsetImport, functions, trainingInfo, configuration, ...modelMetadata } =
    fromBinary(ModelProtoSchema, bytes);
  if (!graph?.node.length || !graph.initializer.length || functions.length || trainingInfo.length ||
      configuration.length || graph.sparseInitializer.length ||
      graph.node.some(n => n.attribute.some(a => a.g || a.graphs.length || a.t || a.tensors.length ||
        a.sparseTensor || a.sparseTensors.length))) {
    throw new Error('Unsupported backbone graph');
  }

  const documentation = new Map<string, unknown>();
  function structure<T extends { docString?: string; metadataProps?: unknown[] }>(key: string, item: T) {
    const { docString, metadataProps, ...data } = item;
    if (docString || metadataProps?.length) documentation.set(key, { docString, metadataProps });
    return data;
  }

  const { initializer, node, name, input, output, valueInfo, ...rest } = structure('graph', graph);
  const layout = new Map<string, { dataType: number; dims: bigint[] }>();
  const values = new Map<string, Float32Array>();
  for (const tensor of initializer) {
    const { name, dataType, dims } = structure('initializer/' + tensor.name, tensor);
    if (!name || values.has(name)) throw new Error('Expected unique initializer names');
    layout.set(name, { dataType, dims });
    values.set(name, fp32(tensor));
  }
  const nodes = node.map((item, index) => {
    const { attribute, ...operation } = structure('node/' + index, item);
    return { ...operation, attribute: attribute.map(a => structure(`node/${index}/${a.name}`, a)) };
  });
  return {
    graph: { irVersion, opsetImport, ...rest, nodes, layout,
      input: input.map(v => structure('input/' + v.name, v)),
      output: output.map(v => structure('output/' + v.name, v)),
      valueInfo: valueInfo.map(v => structure('value/' + v.name, v)) },
    values,
    metadata: { modelMetadata, name, documentation },
  };
}

export function compareClassifierOnnx(measured: Uint8Array, current: Uint8Array) {
  const left = parts(measured), right = parts(current);
  const sameLayout = isDeepStrictEqual(left.graph.layout, right.graph.layout);
  let changed = 0, comparedValues = 0, changedValues = 0, maxAbsoluteDifference = 0;
  if (sameLayout) {
    for (const [name, data] of left.values) {
      const other = right.values.get(name)!;
      const before = changedValues;
      comparedValues += data.length;
      for (let i = 0; i < data.length; i++) {
        if (data[i] !== other[i]) {
          changedValues++;
          maxAbsoluteDifference = Math.max(maxAbsoluteDifference, Math.abs(data[i] - other[i]));
        }
      }
      if (changedValues > before) changed++;
    }
  }
  return {
    graphMatches: isDeepStrictEqual(left.graph, right.graph),
    initializerLayoutMatches: sameLayout,
    initializerValuesMatch: sameLayout ? changed === 0 : null,
    changedInitializers: sameLayout ? changed : null,
    ...(sameLayout && { initializers: left.values.size, comparedValues, changedValues, maxAbsoluteDifference }),
    metadataMatches: isDeepStrictEqual(left.metadata, right.metadata),
  };
}
