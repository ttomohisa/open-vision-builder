import { useEffect, useState, type CSSProperties, type ImgHTMLAttributes } from 'react';

const palette = ['#007c72', '#b3480e', '#5750c5', '#ae2860', '#2565ad', '#646f15'];
export function accent(index: number): CSSProperties {
  return { '--box-color': palette[index % palette.length] } as CSSProperties;
}

export function Preview({ file, ...props }: ImgHTMLAttributes<HTMLImageElement> & { file: File }) {
  const [url, setUrl] = useState<string>();
  useEffect(() => {
    const src = URL.createObjectURL(file);
    setUrl(src);
    return () => URL.revokeObjectURL(src);
  }, [file]);
  return <img {...props} src={url} draggable={false} />;
}
